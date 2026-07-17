import math
from typing import Tuple

import torch
import torch.nn.functional as F

try:
	import triton
	import triton.language as tl
	_TRITON_AVAILABLE = True
except Exception:
	triton = None
	tl = None
	_TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
	@triton.autotune(
		configs=[
			triton.Config({}, num_stages=stages, num_warps=warps)
			for stages in [2, 3, 4]
			for warps in [4, 8]
		],
		key=["n_pad", "D"],
	)
	@triton.jit
	def _block_score_kernel(
		q_ptr,
		k_ptr,
		l_ptr,
		bs_ptr,
		sm_scale,
		n_real,
		m_real,
		m_pad,
		n_pad,
		q_blocks,
		k_blocks,
		D: tl.constexpr,
		BLOCK_Q: tl.constexpr,
		BLOCK_KV: tl.constexpr,
	):
		q_tile_idx = tl.program_id(axis=0)
		bh_tile_idx = tl.program_id(axis=1)

		log2e = 1.4426950408889634

		q_bh = q_ptr + bh_tile_idx * (m_pad * D)
		k_bh = k_ptr + bh_tile_idx * (n_pad * D)
		l_bh = l_ptr + bh_tile_idx * m_pad
		bs_row_base = bs_ptr + bh_tile_idx * (q_blocks * k_blocks) + q_tile_idx * k_blocks

		q_block_ptr = tl.make_block_ptr(
			base=q_bh,
			shape=(m_pad, D),
			strides=(D, 1),
			offsets=(q_tile_idx * BLOCK_Q, 0),
			block_shape=(BLOCK_Q, D),
			order=(1, 0),
		)
		k_block_ptr = tl.make_block_ptr(
			base=k_bh,
			shape=(n_pad, D),
			strides=(D, 1),
			offsets=(0, 0),
			block_shape=(BLOCK_KV, D),
			order=(1, 0),
		)
		l_block_ptr = tl.make_block_ptr(
			base=l_bh,
			shape=(m_pad,),
			strides=(1,),
			offsets=(q_tile_idx * BLOCK_Q,),
			block_shape=(BLOCK_Q,),
			order=(0,),
		)

		q_i = tl.load(q_block_ptr)
		l_i = tl.load(l_block_ptr)

		q_offs = q_tile_idx * BLOCK_Q + tl.arange(0, BLOCK_Q)
		q_valid = q_offs < m_real

		n_full = (n_real // BLOCK_KV) * BLOCK_KV
		j_idx = 0
		for _ in range(0, n_full, BLOCK_KV):
			k_j = tl.load(k_block_ptr)
			k_block_ptr = tl.advance(k_block_ptr, (BLOCK_KV, 0))

			s_ij = tl.dot(q_i, tl.trans(k_j)) * sm_scale
			p_ij = tl.exp2(log2e * (s_ij - l_i[:, None]))
			p_ij = tl.where(q_valid[:, None], p_ij, 0.0)

			score = tl.sum(tl.sum(p_ij, axis=1), axis=0)
			tl.store(bs_row_base + j_idx, score)
			j_idx += 1

		if n_full < n_pad:
			k_j = tl.load(k_block_ptr)

			s_ij = tl.dot(q_i, tl.trans(k_j)) * sm_scale
			kv_offs = n_full + tl.arange(0, BLOCK_KV)
			kv_valid = kv_offs < n_real
			s_ij = tl.where(kv_valid[None, :], s_ij, float("-inf"))

			p_ij = tl.exp2(log2e * (s_ij - l_i[:, None]))
			p_ij = tl.where(kv_valid[None, :], p_ij, 0.0)
			p_ij = tl.where(q_valid[:, None], p_ij, 0.0)

			score = tl.sum(tl.sum(p_ij, axis=1), axis=0)
			tl.store(bs_row_base + j_idx, score)


def rapid_full_attn_score_triton(
	query_states: torch.Tensor,
	key_states: torch.Tensor,
	value_states: torch.Tensor,
	*,
	block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
	if not _TRITON_AVAILABLE:
		raise RuntimeError("Triton is not available")
	if not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
		raise RuntimeError("Flash attention aten op is required")
	if block_size != 128:
		raise ValueError("Only block_size=128 is supported")
	if query_states.ndim != 4 or key_states.ndim != 4 or value_states.ndim != 4:
		raise ValueError("Expected Q, K, V to have rank 4: (batch, heads, seq, dim)")
	if query_states.device.type != "cuda":
		raise ValueError("Triton path requires CUDA tensors")
	if key_states.device != query_states.device or value_states.device != query_states.device:
		raise ValueError("Q, K, V must be on the same device")
	if key_states.dtype != query_states.dtype or value_states.dtype != query_states.dtype:
		raise ValueError("Q, K, V must have the same dtype")

	batch, heads, q_len, head_dim = query_states.shape
	_, _, k_len, k_dim = key_states.shape
	if k_dim != head_dim or value_states.shape[-1] != head_dim:
		raise ValueError("Q, K, V head_dim must match")

	sm_scale = 1.0 / math.sqrt(head_dim)
	attn_output, logsumexp, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
		query_states.contiguous(),
		key_states.contiguous(),
		value_states.contiguous(),
		0.0,
		False,
		False,
		scale=sm_scale,
	)

	q_blocks = math.ceil(q_len / block_size)
	k_blocks = math.ceil(k_len / block_size)
	m_pad = q_blocks * block_size
	n_pad = k_blocks * block_size

	def _pad_seq(x: torch.Tensor, target_len: int) -> torch.Tensor:
		cur_len = x.shape[2]
		if cur_len >= target_len:
			return x[:, :, :target_len, :].contiguous()
		return F.pad(x, (0, 0, 0, target_len - cur_len)).contiguous()

	q_pad = _pad_seq(query_states, m_pad)
	k_pad = _pad_seq(key_states, n_pad)

	lse = logsumexp[:, :, :q_len]
	if m_pad > q_len:
		lse = F.pad(lse, (0, m_pad - q_len), value=float("inf"))
	lse = lse.reshape(batch * heads, m_pad).contiguous()

	q_flat = q_pad.reshape(batch * heads, m_pad, head_dim)
	k_flat = k_pad.reshape(batch * heads, n_pad, head_dim)
	bs = torch.empty((batch * heads, q_blocks, k_blocks), device=query_states.device, dtype=torch.float32)

	grid = (q_blocks, batch * heads)
	_block_score_kernel[grid](
		q_flat,
		k_flat,
		lse,
		bs,
		sm_scale,
		k_len,
		q_len,
		m_pad,
		n_pad,
		q_blocks,
		k_blocks,
		D=head_dim,
		BLOCK_Q=block_size,
		BLOCK_KV=block_size,
	)

	return attn_output, bs.view(batch, heads, q_blocks, k_blocks)


def rapid_full_attn_score_func(
	query_states: torch.Tensor,
	key_states: torch.Tensor,
	value_states: torch.Tensor,
	*,
	block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
	return rapid_full_attn_score_triton(
		query_states,
		key_states,
		value_states,
		block_size=block_size,
	)
