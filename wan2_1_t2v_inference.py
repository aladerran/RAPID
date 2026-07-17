import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from diffusers.utils import export_to_video
from diffusers import AutoencoderKLWan, DiffusionPipeline
from rapid.models.wan2_1.attention import replace_wan2_1_attn_processor
from rapid.tracking import (
    apply_step_tracking_kwargs,
    get_step_tracker,
    hook_pipeline_for_step_tracking,
)
from rapid.utils import set_seed

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wan2.1 T2V inference with RAPID attention")
    parser.add_argument("--model_path", type=str, default="Wan-AI/Wan2.1-T2V-14B-Diffusers", 
                       help="Path to the pre-trained model or model identifier from Hugging Face")
    parser.add_argument("--height", type=int, default=720, help="Video frame height")
    parser.add_argument("--width", type=int, default=1280, help="Video frame width")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames to generate")
    parser.add_argument("--inference_steps", type=int, default=50, help="Number of inference steps")
    parser.add_argument("--use_rapid", action="store_true", default=False, help="Enable RAPID sparse attention")
    parser.add_argument("--warmup-steps", type=int, default=10, help="Warmup steps before sparse attention")
    parser.add_argument("--debug_attn", action="store_true", help="Enable RAPID attention debug output")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile transformer; skips full warmup when ~/.cache/rapid/wan2_1_t2v_compile_warmup_<14b|1.3b>.json "
        "matches. Env: RAPID_FORCE_COMPILE_WARMUP=1 or RAPID_SKIP_COMPILE_WARMUP=1.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=("auto", "float16", "bfloat16"),
        help="Compute dtype for transformer / text encoder. VAE stays float32 (Diffusers Wan recommendation). "
        "'auto' uses bfloat16 on CUDA when supported, else float16.",
    )
    return parser.parse_args()


def _resolve_compute_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _default_rapid_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(base) if base else Path.home() / ".cache"
    return root / "rapid"


def _model_size_tag(model_path: str) -> str:
    m = re.search(r"T2V-(\d+(?:\.\d+)?)\s*B\b", model_path, re.IGNORECASE)
    if m:
        return f"{m.group(1)}b".lower()
    base = os.path.basename(model_path.rstrip("/"))
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("_")[:64]
    return slug or "unknown"


def _compile_warmup_marker_path(model_path: str) -> Path:
    tag = _model_size_tag(model_path)
    return _default_rapid_cache_dir() / f"wan2_1_t2v_compile_warmup_{tag}.json"


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _should_run_compile_warmup(marker_path: Path, fp: dict) -> bool:
    skip = _env_truthy("RAPID_SKIP_COMPILE_WARMUP")
    force = _env_truthy("RAPID_FORCE_COMPILE_WARMUP")
    if skip and force:
        raise ValueError("Set at most one of RAPID_SKIP_COMPILE_WARMUP and RAPID_FORCE_COMPILE_WARMUP.")
    if force:
        return True
    if skip:
        return False
    return not _fingerprint_matches_saved(marker_path, fp)


def _compile_warmup_fingerprint(args: argparse.Namespace, compute_dtype: torch.dtype) -> dict:
    mp = args.model_path
    if os.path.isdir(mp):
        mp = os.path.abspath(mp)
    return {
        "model_path": mp,
        "model_size_tag": _model_size_tag(args.model_path),
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "num_inference_steps": args.inference_steps,
        "use_rapid": args.use_rapid,
        "warmup_steps": args.warmup_steps,
        "dtype": str(compute_dtype),
        "torch": torch.__version__,
        "compile_mode": "max-autotune-no-cudagraphs",
    }


def _fingerprint_matches_saved(path: Path, fp: dict) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return saved == fp


def _write_warmup_marker(path: Path, fp: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fp, f, indent=2, sort_keys=True)


def reset_rapid_inference_state(pipe) -> None:
    get_step_tracker().reset()
    reset = getattr(pipe.transformer, "reset_rapid_cache", None)
    if callable(reset):
        reset()


def main() -> None:
    args = parse_args()
    set_seed(42)

    compute_dtype = _resolve_compute_dtype(args.dtype)
    vae = AutoencoderKLWan.from_pretrained(
        args.model_path, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = DiffusionPipeline.from_pretrained(
        args.model_path, vae=vae, torch_dtype=compute_dtype
    )
    pipe.to("cuda")

    if args.use_rapid:
        pipe.transformer = replace_wan2_1_attn_processor(
            pipe.transformer, use_rapid=True, warmup_steps=args.warmup_steps,
            block_size=128, k_min_ratio=0.1, tau=0.6, debug=args.debug_attn
        )
        hook_pipeline_for_step_tracking(pipe)
        pipe.transformer.reset_rapid_cache()
        print("RAPID attention processors enabled with callback-based step tracking")

    if args.compile:
        pipe.transformer = torch.compile(
            pipe.transformer, mode="max-autotune-no-cudagraphs"
        )

    prompt = "A cat and a dog baking a cake together in a kitchen. The cat is carefully measuring flour, while the dog is stirring the batter with a wooden spoon. The kitchen is cozy, with sunlight streaming through the window."
    negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

    if args.compile:
        warmup_fp = _compile_warmup_fingerprint(args, compute_dtype)
        marker_path = _compile_warmup_marker_path(args.model_path)
        run_compile_warmup = _should_run_compile_warmup(marker_path, warmup_fp)

        if run_compile_warmup:
            print("Running warmup inference (torch.compile)...")
            warmup_kwargs = dict(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=args.inference_steps,
            )
            warmup_kwargs = apply_step_tracking_kwargs(pipe, warmup_kwargs)
            _ = pipe(**warmup_kwargs).frames[0]
            _write_warmup_marker(marker_path, warmup_fp)
            print("Warmup complete!")
        else:
            print(
                f"Skipping compile warmup (fingerprint matches {marker_path}); "
                "reuse existing Inductor cache."
            )

        if args.use_rapid:
            reset_rapid_inference_state(pipe)

    print(f"Generating video with {args.num_frames} frames...")
    start_time = time.time()
    call_kwargs = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.inference_steps,
    )
    call_kwargs = apply_step_tracking_kwargs(pipe, call_kwargs)
    output = pipe(**call_kwargs).frames[0]
    elapsed_time = time.time() - start_time
    
    print(f"Inference time: {elapsed_time:.2f}s")
    print("Exporting video...")

    suffix_parts = []
    suffix_parts.append("rapid" if args.use_rapid else "baseline")
    suffix_parts.append("compiled" if args.compile else "eager")
    suffix_parts.append(_model_size_tag(args.model_path))
    output_filename = f"output_{'_'.join(suffix_parts)}.mp4"

    export_to_video(output, output_filename, fps=16)
    print(f"Video generation complete! Output saved as '{output_filename}'")


if __name__ == "__main__":
    main()