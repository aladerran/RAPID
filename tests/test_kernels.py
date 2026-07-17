import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rapid.kernels as rapid_kernels


def _rapid_full_attn_score_func_(
	query_states: torch.Tensor,
	key_states: torch.Tensor,
	value_states: torch.Tensor,
	*,
	block_size: int = 128,
):
	batch, heads, q_len, head_dim = query_states.shape
	_, _, k_len, _ = key_states.shape

	scale = 1.0 / math.sqrt(head_dim)
	attn_logits = torch.matmul(query_states, key_states.transpose(-1, -2)).to(torch.float32)
	attn_logits.mul_(scale)
	attn_probs = torch.softmax(attn_logits, dim=-1)

	attn_output = torch.matmul(attn_probs.to(value_states.dtype), value_states)
	attn_output = attn_output.to(query_states.dtype)

	q_blocks = (q_len + block_size - 1) // block_size
	k_blocks = (k_len + block_size - 1) // block_size
	pad_q = q_blocks * block_size - q_len
	pad_k = k_blocks * block_size - k_len
	if pad_q or pad_k:
		attn_probs = F.pad(attn_probs, (0, pad_k, 0, pad_q))

	attn_probs = attn_probs.view(batch, heads, q_blocks, block_size, k_blocks, block_size)
	block_scores = attn_probs.sum(dim=(3, 5))
	return attn_output, block_scores


def test_triton_vs_func(
	*,
	B: int = 1,
	H: int = 2,
	N: int = 7560,
	D: int = 128,
	block_size: int = 128,
	dtype: torch.dtype = torch.float16,
	atol_out: float = 1e-2,
	rtol_bs: float = 0.05,
) -> None:
	"""Compare Triton impl vs reference on output and block_scores."""
	if not torch.cuda.is_available():
		pytest.skip("CUDA is required")
	if not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
		pytest.skip("Flash attention aten op is required")

	device = "cuda"
	torch.manual_seed(0)

	q = torch.randn(B, H, N, D, dtype=dtype, device=device)
	k = torch.randn(B, H, N, D, dtype=dtype, device=device)
	v = torch.randn(B, H, N, D, dtype=dtype, device=device)

	out_tri, bs_tri = rapid_kernels.rapid_full_attn_score_func(q, k, v, block_size=block_size)
	out_ref, bs_ref = _rapid_full_attn_score_func_(q, k, v, block_size=block_size)

	out_diff = (out_tri.float() - out_ref.float()).abs().max().item()
	out_mean = (out_tri.float() - out_ref.float()).abs().mean().item()
	bs_diff = (bs_tri.float() - bs_ref.float()).abs().max().item()
	bs_rdiff = ((bs_tri - bs_ref).float().abs() / (bs_ref.float().abs() + 1e-6)).max().item()

	ok_out = out_diff < atol_out
	ok_bs = bs_rdiff < rtol_bs

	print(f"[triton vs func] B={B} H={H} N={N} D={D}")
	print(f"  output:       max_diff={out_diff:.4e}  mean_diff={out_mean:.4e}  [{'PASS' if ok_out else 'FAIL'}]")
	print(f"  block_scores: max_abs_diff={bs_diff:.4e}  max_rel_diff={bs_rdiff:.4e}  [{'PASS' if ok_bs else 'FAIL'}]")
	assert ok_out and ok_bs


def bench_rapid_attn_vs_sdpa(
	B: int = 1,
	H: int = 40,
	N: int = 75600,
	D: int = 128,
	dtype: torch.dtype = torch.float16,
	warmup: int = 2,
	rep: int = 10,
) -> None:
	"""Benchmark rapid_full_attn_score_func vs torch.sdpa."""
	if not torch.cuda.is_available():
		pytest.skip("CUDA is required")
	if not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
		pytest.skip("Flash attention aten op is required")

	device = "cuda"
	torch.manual_seed(0)
	sm_scale = 1.0 / math.sqrt(D)

	q = torch.randn(B, H, N, D, dtype=dtype, device=device)
	k = torch.randn(B, H, N, D, dtype=dtype, device=device)
	v = torch.randn(B, H, N, D, dtype=dtype, device=device)

	ms_triton = triton.testing.do_bench(
		lambda: rapid_kernels.rapid_full_attn_score_func(q, k, v),
		warmup=warmup,
		rep=rep,
	)
	ms_sdpa = triton.testing.do_bench(
		lambda: F.scaled_dot_product_attention(q, k, v, scale=sm_scale),
		warmup=warmup,
		rep=rep,
	)

	speedup = ms_sdpa / ms_triton
	bytes_io = 4 * B * H * N * D * torch.finfo(dtype).bits // 8
	bw_triton = bytes_io / (ms_triton * 1e-3) / 1e9
	bw_sdpa = bytes_io / (ms_sdpa * 1e-3) / 1e9

	print(f"[Benchmark] B={B} H={H} N={N} D={D} {dtype}")
	print(f"  {'':>22} {'ms':>10} {'GB/s':>10}")
	print(f"  {'rapid_attn (triton)':>22} {ms_triton:>10.3f} {bw_triton:>10.1f}")
	print(f"  {'torch.sdpa':>22} {ms_sdpa:>10.3f} {bw_sdpa:>10.1f}")
	print(f"  {'speedup':>22} {speedup:>10.2f}x")


def test_bench_rapid_attn_vs_sdpa() -> None:
	bench_rapid_attn_vs_sdpa()
