from __future__ import annotations

from typing import Callable, Dict, Optional


class StepTracker:
    """Stores diffusion step state for RAPID attention processors."""

    def __init__(self) -> None:
        self.current_step: int = 0

    def reset(self) -> None:
        self.current_step = 0

    def set_step(self, step: int) -> None:
        """Set the current denoising step."""
        self.current_step = step

    def get_step(self) -> int:
        """Get the current denoising step."""
        return self.current_step


_step_tracker = StepTracker()


def get_step_tracker() -> StepTracker:
    """Get the global step tracker instance."""
    return _step_tracker


def _make_tracking_callback(
    user_callback: Optional[Callable[..., Dict[str, object]]],
) -> Callable[..., Dict[str, object]]:
    def update_processor_runtime_step(pipeline, step_index: int) -> None:
        transformer = getattr(pipeline, "transformer", None)
        if transformer is None:
            return
        for block in getattr(transformer, "blocks", []):
            if not hasattr(block, "attn1") or not hasattr(block.attn1, "processor"):
                continue
            processor = block.attn1.processor
            if hasattr(processor, "set_runtime_step"):
                processor.set_runtime_step(step_index)

    def callback(pipeline, step_index, timestep, callback_kwargs):
        # step_index is managed by Diffusers scheduler loop.
        step = int(step_index)
        _step_tracker.set_step(step)
        update_processor_runtime_step(pipeline, step)
        if user_callback is not None:
            return user_callback(pipeline, step_index, timestep, callback_kwargs)
        return callback_kwargs

    return callback


def patch_model_processors(model):
    """Backward-compatible API. No per-processor patching is needed now."""
    processors = []
    for block in getattr(model, "blocks", []):
        if hasattr(block, "attn1") and hasattr(block.attn1, "processor"):
            processor = block.attn1.processor
            if hasattr(processor, "use_rapid") and processor.use_rapid:
                processors.append(processor)
    return processors


def hook_pipeline_for_step_tracking(pipeline):
    """Mark pipeline as using callback-based step tracking."""
    pipeline._rapid_step_tracking_hooked = True
    return pipeline


def apply_step_tracking_kwargs(pipeline, call_kwargs: Dict[str, object]) -> Dict[str, object]:
    """Inject callback_on_step_end into a pipeline call kwargs dict."""
    if not getattr(pipeline, "_rapid_step_tracking_hooked", False):
        return call_kwargs

    step_tracker = get_step_tracker()
    step_tracker.reset()
    user_callback = call_kwargs.get("callback_on_step_end")
    call_kwargs["callback_on_step_end"] = _make_tracking_callback(user_callback)
    return call_kwargs
