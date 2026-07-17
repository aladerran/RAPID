import torch
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
from diffusers.models.transformers.transformer_wan import (
    WanAttention,
    _get_added_kv_projections,
    _get_qkv_projections,
)
from rapid.rapid_attn import rapid_attn_func


class WanAttnProcessor:
    """RAPID attention processor for Wan2.1 model with two-stage attention."""
    
    _attention_backend = None

    def __init__(
        self,
        *,
        use_rapid: bool = False,
        warmup_steps: int = 1,
        block_size: int = 128,
        k_min_ratio: float = 0.1,
        tau: float = 0.9,
        debug: bool = False,
    ) -> None:
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "WanAttnProcessor requires PyTorch 2.0. To use it, please upgrade PyTorch to version 2.0 or higher."
            )

        self.use_rapid = use_rapid
        self.warmup_steps = max(0, warmup_steps)
        self.block_size = block_size
        self.k_min_ratio = k_min_ratio
        self.tau = tau
        self.debug = debug
        self.score_based_mask: Optional[torch.Tensor] = None
        # Runtime phase is updated from the diffusion callback:
        # 0 -> dense warmup, 1 -> build mask once, 2 -> sparse reuse
        self._runtime_phase: int = 0

    def reset_cache(self) -> None:
        if hasattr(self, '_rapid_states') and self._rapid_states is not None:
            self._rapid_states.clear()
        self.score_based_mask = None
        self._runtime_phase = 0

    def set_runtime_step(self, step: int) -> None:
        if step < self.warmup_steps:
            self._runtime_phase = 0
        elif step == self.warmup_steps and self.score_based_mask is None:
            self._runtime_phase = 1
        else:
            self._runtime_phase = 2

    @torch._dynamo.disable
    def _run_rapid_warmup(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        query_t = query.transpose(1, 2)
        key_t = key.transpose(1, 2)
        value_t = value.transpose(1, 2)
        hidden_states, self.score_based_mask = rapid_attn_func(
            query_t,
            key_t,
            value_t,
            k_min=self.k_min_ratio,
            tau=self.tau,
            block_size=self.block_size,
            do_full_attn=True,
            score_based_mask=None,
            debug=self.debug,
        )
        return hidden_states.transpose(1, 2)

    @torch._dynamo.disable
    def _run_rapid_sparse_or_fallback(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.score_based_mask is not None:
            query_t = query.transpose(1, 2)
            key_t = key.transpose(1, 2)
            value_t = value.transpose(1, 2)
            hidden_states, _ = rapid_attn_func(
                query_t,
                key_t,
                value_t,
                k_min=self.k_min_ratio,
                tau=self.tau,
                block_size=self.block_size,
                do_full_attn=False,
                score_based_mask=self.score_based_mask,
                debug=self.debug,
            )
            return hidden_states.transpose(1, 2)

        # Fallback for safety when no sparse mask is available.
        return dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
        )

    def __call__(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        step: Optional[int] = None,
    ) -> torch.Tensor:
        # Keep optional `step` for backward compatibility.
        if step is not None:
            self.set_runtime_step(int(step))

        if self.debug:
            print(
                f"[RAPID DEBUG] Phase {self._runtime_phase}, Warmup steps: {self.warmup_steps}, "
                f"Has mask: {self.score_based_mask is not None}"
            )

        # Handle image context for I2V task
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            # 512 is the context length of the text encoder, hardcoded for now
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)

            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))

            hidden_states_img = dispatch_attention_fn(
                query,
                key_img,
                value_img,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
            )
            hidden_states_img = hidden_states_img.flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        # Two-stage RAPID attention
        if self.use_rapid:
            if self._runtime_phase == 0:
                # Pre-warmup: full attention
                hidden_states = dispatch_attention_fn(
                    query, key, value, attn_mask=attention_mask,
                    dropout_p=0.0, is_causal=False, backend=self._attention_backend
                )
            elif self._runtime_phase == 1:
                # Warmup step: build mask once, then reuse immediately in the
                # same diffusion step (e.g. CFG second pass).
                if self.score_based_mask is None:
                    hidden_states = self._run_rapid_warmup(query, key, value)
                else:
                    hidden_states = self._run_rapid_sparse_or_fallback(
                        query, key, value, attention_mask
                    )
            else:
                # Post-warmup: sparse path (or dense fallback) out of compiled path.
                hidden_states = self._run_rapid_sparse_or_fallback(
                    query, key, value, attention_mask
                )
        else:
            # Standard full attention
            hidden_states = dispatch_attention_fn(
                query, key, value, attn_mask=attention_mask,
                dropout_p=0.0, is_causal=False, backend=self._attention_backend
            )

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states
    

def replace_wan2_1_attn_processor(
    model: WanTransformer3DModel,
    *,
    use_rapid: bool = True,
    warmup_steps: int = 1,
    block_size: int = 128,
    k_min_ratio: float = 0.1,
    tau: float = 0.9,
    debug: bool = False,
) -> WanTransformer3DModel:
    """Replace attention processors in Wan2.1 model with RAPID processors."""
    processors = []
    # `attn2` processors are typically stateless in Wan2.1. Sharing one instance
    # across blocks avoids Dynamo object-id guards that can trigger recompiles.
    shared_attn2_processor = None
    if len(model.blocks) > 0 and hasattr(model.blocks[0], "attn2"):
        shared_attn2_processor = model.blocks[0].attn2.processor
    
    for idx, block in enumerate(model.blocks):
        if shared_attn2_processor is not None and hasattr(block, "attn2"):
            block.attn2.processor = shared_attn2_processor

        if idx < 1:
            continue

        processor = WanAttnProcessor(
            use_rapid=use_rapid, warmup_steps=warmup_steps, block_size=block_size,
            k_min_ratio=k_min_ratio, tau=tau, debug=debug
        )
        
        processors.append(processor)
        block.attn1.processor = processor
    
    def reset_rapid_cache():
        for processor in processors:
            processor.reset_cache()
    
    model.reset_rapid_cache = reset_rapid_cache
    return model
