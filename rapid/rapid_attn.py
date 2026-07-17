import torch
import math
import torch.nn.functional as F
from rapid.kernels import rapid_full_attn_score_func
from block_sparse_attn import block_sparse_attn_func


def rapid_mask_gen_func(
    importance_scores: torch.Tensor,
    k_min_ratio: float = 0.1,
    tau: float = 0.9
) -> torch.Tensor:
    """Generate binary mask using hybrid top-k and cumulative thresholding."""
    batch_size, head_num, chunk_num, block_num = importance_scores.shape
    device = importance_scores.device
    
    scores = importance_scores.to(torch.float32)    
    mask = torch.zeros_like(scores, dtype=torch.bool)
    total_scores = scores.sum(dim=-1, keepdim=True)
    
    if isinstance(tau, torch.Tensor):
        tau = tau.to(torch.float32)
        required_sum = total_scores * tau.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(
            (batch_size, head_num, chunk_num, 1)
        ).to(device)
    else:
        required_sum = total_scores * tau
    
    # Step 1: Top-k selection - if specified
    if k_min_ratio is not None and k_min_ratio > 0:
        k_min = max(1, int(k_min_ratio * block_num))
        k_min = min(k_min, block_num)
        
        _, top_k_indices = torch.topk(scores, k=k_min, dim=-1, largest=True)
        
        batch_indices = torch.arange(batch_size, device=device)[:, None, None, None]
        head_indices = torch.arange(head_num, device=device)[None, :, None, None]
        chunk_indices = torch.arange(chunk_num, device=device)[None, None, :, None]
        mask[batch_indices, head_indices, chunk_indices, top_k_indices] = True
    
    # Step 2: Cumulative thresholding
    sorted_values, sorted_indices = torch.sort(scores, dim=-1, descending=True)
    
    cumulative_sum = torch.cat([
        torch.zeros((batch_size, head_num, chunk_num, 1), device=device),
        sorted_values[:, :, :, :-1]
    ], dim=-1).cumsum(dim=-1)
    
    should_select = cumulative_sum < required_sum
    
    mask_flat = mask.view(batch_size, head_num * chunk_num, block_num)
    indices_flat = sorted_indices.view(batch_size, head_num * chunk_num, block_num)
    should_select_flat = should_select.view(batch_size, head_num * chunk_num, block_num)
    
    batch_idx_flat = torch.arange(batch_size, device=device)[:, None, None]
    seq_idx_flat = torch.arange(head_num * chunk_num, device=device)[None, :, None]
    
    mask_flat[batch_idx_flat, seq_idx_flat, indices_flat] |= should_select_flat
    mask = mask_flat.view(batch_size, head_num, chunk_num, block_num)
    
    return mask


@torch._dynamo.disable
def rapid_attn_func(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    k_min: float = 0.1,
    tau: float = 0.9,
    block_size: int = 128,
    do_full_attn: bool = False,
    score_based_mask: torch.Tensor = None,
    *,
    debug: bool = False,
):
    """Compute attention using either full (dense) or sparse block-based attention.

    This function calls a custom CUDA extension (`block_sparse_attn_func`) that
    is not fully traceable by TorchDynamo/Inductor. Keeping it out of compiled
    graphs avoids excessive recompiles and graph breaks in compiled inference.
    """
    batch_size, num_heads, k_len, head_dim = key_states.shape
    _, _, q_len, _ = query_states.shape
    
    q_block_num = (q_len + block_size - 1) // block_size
    k_block_num = (k_len + block_size - 1) // block_size
    
    # Generate mask from full attention
    if score_based_mask is None:
        full_attn_output, block_level_scores = rapid_full_attn_score_func(
            query_states, key_states, value_states, block_size=block_size
        )
        score_based_mask = rapid_mask_gen_func(block_level_scores, k_min_ratio=k_min, tau=tau)
        if do_full_attn:
            return full_attn_output, score_based_mask
    
    # Compute sparse attention
    device = query_states.device
    if key_states.device != device:
        key_states = key_states.to(device)
    if value_states.device != device:
        value_states = value_states.to(device)
    if score_based_mask.device != device:
        score_based_mask = score_based_mask.to(device)
    
    assert block_size == 128, "Only block_size=128 supported"
    assert batch_size == 1, "Only batch_size=1 supported"
    
    # Reshape for block_sparse_attn_func: (batch, heads, seq, dim) -> (seq, heads, dim)
    query_states = query_states.transpose(1, 2).view(q_len, num_heads, head_dim)
    key_states = key_states.transpose(1, 2).view(k_len, num_heads, head_dim)
    value_states = value_states.transpose(1, 2).view(k_len, num_heads, head_dim)
    
    q_cu_seq_lens = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    k_cu_seq_lens = torch.tensor([0, k_len], dtype=torch.int32, device=device)
    head_mask_type = torch.ones(num_heads, dtype=torch.int32, device=device)
    
    sparse_attn_output = block_sparse_attn_func(
        query_states, key_states, value_states,
        q_cu_seq_lens, k_cu_seq_lens, head_mask_type, None,
        score_based_mask[:, :, :q_block_num, :k_block_num].contiguous(),
        q_len, k_len, p_dropout=0.0, deterministic=True, is_causal=False
    )
    
    sparse_attn_output = sparse_attn_output.view(batch_size, q_len, num_heads, head_dim).transpose(1, 2)
    del query_states
    
    if debug:
        total_blocks = q_block_num * k_block_num * num_heads
        active_blocks = score_based_mask[:, :, :q_block_num, :k_block_num].sum().item()
        density = active_blocks / total_blocks
        print(f"Attention Density: {density:.4f} ({active_blocks}/{total_blocks} blocks)")
    
    return sparse_attn_output, score_based_mask
