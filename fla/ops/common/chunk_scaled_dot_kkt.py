# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang


import os

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.op import exp
from fla.utils import autotune_cache_kwargs


def _chunk_scaled_dot_kkt_fwd_torch(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    B, T, H, _ = k.shape
    A = torch.zeros(B, T, H, chunk_size, device=k.device, dtype=output_dtype)

    if cu_seqlens is not None:
        # Variable-length mode in FLA expects flattened input with B=1.
        if B != 1:
            raise RuntimeError(f"Varlen fallback expects B=1, got B={B}")
        seq_ranges = [
            (int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item()))
            for i in range(cu_seqlens.numel() - 1)
        ]
    else:
        seq_ranges = [(0, T)]

    for b in range(B):
        for bos, eos in seq_ranges:
            t = bos
            while t < eos:
                end = min(t + chunk_size, eos)
                L = end - t
                kc = k[b:b + 1, t:end].permute(0, 2, 1, 3)  # [1, H, L, K]
                dots = torch.matmul(kc, kc.transpose(-1, -2))  # [1, H, L, L]

                gc = g[b:b + 1, t:end].permute(0, 2, 1)  # [1, H, L]
                dots = dots * torch.exp(gc.unsqueeze(-1) - gc.unsqueeze(-2))

                bb = beta[b:b + 1, t:end].permute(0, 2, 1)  # [1, H, L]
                dots = dots * bb.unsqueeze(-1)

                mask = torch.tril(
                    torch.ones(L, L, device=k.device, dtype=torch.bool),
                    diagonal=-1,
                )
                dots = dots.masked_fill(~mask, 0)
                A[b:b + 1, t:end, :, :L] = dots.permute(0, 2, 1, 3).to(output_dtype)
                t += chunk_size
    return A


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 64, 128]
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'K', 'BT', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_scaled_dot_kkt_fwd_kernel(
    k,
    g,
    beta,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    p_b = tl.make_block_ptr(beta + bos*H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    b_b = tl.load(p_b, boundary_check=(0,))

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + (bos*H + i_h) * K, (T, K), (H*K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_A += tl.dot(b_k, tl.trans(b_k))

    if USE_G:
        p_g = tl.make_block_ptr(g + bos*H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_g_diff = b_g[:, None] - b_g[None, :]
        b_A *= exp(b_g_diff)
    b_A *= b_b[:, None]

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)
    p_A = tl.make_block_ptr(A + (bos*H + i_h) * BT, (T, BT), (BT*H, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), boundary_check=(0, 1))


def chunk_scaled_dot_kkt_fwd(
    k: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    r"""
    Compute beta * K * K^T.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, H]`.
        g (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, H]`. Default: `None`.
        gk (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, H, K]` applied to the key tensor. Default: `None`.
        cu_seqlens (torch.LongTensor):
            The cumulative sequence lengths of the input tensor.
            Default: None
        chunk_size (int):
            The chunk size. Default: 64.
        output_dtype (torch.dtype):
            The dtype of the output tensor. Default: `torch.float32`

    Returns:
        beta * K * K^T of shape `[B, T, H, BT]` where `BT` is the chunk size.
    """
    if k.device.type == "npu":
        g_npu = g
        if g_npu is None:
            # DeltaNet path has no gate; use zero log-gate so exp(g_i - g_j) == 1.
            g_npu = k.new_zeros((k.shape[0], k.shape[1], k.shape[2]), dtype=torch.float32)

        # Default to stable torch implementation on Ascend to avoid vector-core OOB.
        # Set FLA_NPU_USE_TRITON_CHUNK_KKT=1 to explicitly enable Triton NPU kernel.
        use_triton_npu = os.environ.get("FLA_NPU_USE_TRITON_CHUNK_KKT", "0") == "1"
        if (not use_triton_npu) or (cu_seqlens is not None):
            return _chunk_scaled_dot_kkt_fwd_torch(
                k=k,
                g=g_npu,
                beta=beta,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                output_dtype=output_dtype,
            )

        from fla.ops.common.chunk_scaled_dot_kkt_npu import chunk_scaled_dot_kkt_fwd as npu_chunk_scaled_dot_kkt_fwd
        return npu_chunk_scaled_dot_kkt_fwd(
            k=k,
            g=g_npu,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            output_dtype=output_dtype,
        )

    B, T, H, K = k.shape
    BT = chunk_size
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    A = torch.empty(B, T, H, BT, device=k.device, dtype=output_dtype)
    chunk_scaled_dot_kkt_fwd_kernel[(NT, B * H)](
        k=k,
        g=g,
        beta=beta,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
    )
    return A
