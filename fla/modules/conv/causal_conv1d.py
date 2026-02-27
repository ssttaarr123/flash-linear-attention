# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""Main interface for causal 1D convolution operations."""

import torch
import torch.nn.functional as F

from fla.ops.cp import FLACPContext
from fla.utils import input_guard


def _causal_conv1d_torch_single(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    activation: str | None,
) -> torch.Tensor:
    # x: [B, T, D], weight: [D, W]
    B, T, D = x.shape
    W = weight.shape[1]
    out_dtype = x.dtype

    # Avoid conv1d op on NPU fallback path; compute causal depthwise conv by shifts.
    x_work = x.to(torch.float32)
    w_work = weight.to(torch.float32)
    y = x_work.new_zeros(B, T, D)
    for j in range(W):
        lag = W - 1 - j
        wj = w_work[:, j].view(1, 1, D)
        if lag == 0:
            y += x_work * wj
        else:
            y[:, lag:, :] += x_work[:, :T - lag, :] * wj
    if bias is not None:
        y = y + bias.to(y.dtype).view(1, 1, D)
    if residual is not None:
        y = y + residual.to(y.dtype)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    return y.to(out_dtype)


def _causal_conv1d_torch_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    output_final_state: bool,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, D = x.shape
    W = weight.shape[1]
    y = torch.empty_like(x)

    if cu_seqlens is None:
        y = _causal_conv1d_torch_single(x, weight, bias, residual, activation)
        final_state = None
        if output_final_state:
            final_state = x.new_zeros(B, D, W)
            x_t = x.transpose(1, 2).contiguous()
            if T >= W:
                final_state.copy_(x_t[..., T - W:T])
            elif T > 0:
                final_state[..., W - T:].copy_(x_t)
        return y, final_state

    if B != 1:
        raise ValueError(f"Expected B=1 for varlen causal conv fallback, got B={B}")

    cu_cpu = cu_seqlens.to("cpu")
    n_seq = cu_cpu.numel() - 1
    final_state = x.new_zeros(n_seq, D, W) if output_final_state else None
    for i in range(n_seq):
        bos = int(cu_cpu[i].item())
        eos = int(cu_cpu[i + 1].item())
        if eos <= bos:
            continue
        x_i = x[:, bos:eos, :]
        r_i = residual[:, bos:eos, :] if residual is not None else None
        y[:, bos:eos, :] = _causal_conv1d_torch_single(
            x=x_i,
            weight=weight,
            bias=bias,
            residual=r_i,
            activation=activation,
        )
        if output_final_state:
            x_i_t = x_i.transpose(1, 2).contiguous()
            L = eos - bos
            if L >= W:
                final_state[i].copy_(x_i_t[0, :, L - W:L])
            else:
                final_state[i, :, W - L:].copy_(x_i_t[0])
    return y, final_state


@input_guard(no_guard_contiguous=["x"])
def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool | None = False,
    activation: str | None = None,
    backend: str | None = 'triton',
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    **kwargs,
):
    """
    A causal 1D convolution implementation that powers Mamba/Mamba2 and DeltaNet architectures.

    When a residual connection is provided, this implements the Canon operation
    described in the paper at https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5240330.

    Args:
        x (torch.Tensor):
            Input tensor of shape [B, T, D].
        weight (Optional[torch.Tensor]):
            Weight tensor of shape [D, W]. Default: `None`.
        bias (Optional[torch.Tensor]):
            Bias tensor of shape [D]. Default: `None`.
        residual (Optional[torch.Tensor]):
            Residual tensor of shape [B, T, D]. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state tensor of shape [N, D, W],
            where `N` is the number of sequences in the batch and `W` is the kernel size.
            If provided, the initial state is used to initialize the cache. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape [N, D, W]. Default: `False`.
        activation (Optional[str]):
            Activations applied to output, only `swish`/`silu` or `None` (i.e., no activation) are supported.
            Default: `None`.
        backend (Optional[str]):
            Specifies the backend to use for the convolution operation. Supported values are `'cuda'` 、 `'triton'` and `'mix'`.
            Default: `'triton'`.
        cu_seqlens (Optional[torch.Tensor]):
            Cumulative sequence lengths (optional)
        chunk_indices (Optional[torch.LongTensor]):
            Chunk indices for variable-length sequences (optional)

    Returns:
        Tuple of (output, final_state).
        If `output_final_state` is `False`, the final state is `None`.
    """
    # Import here to avoid circular dependencies
    from fla.modules.conv.cp import causal_conv1d_cp
    from fla.modules.conv.cuda import causal_conv1d_cuda, fast_causal_conv1d_fn
    from fla.modules.conv.triton import CausalConv1dFunction

    if x.device.type == "npu":
        return _causal_conv1d_torch_fallback(
            x=x,
            weight=weight,
            bias=bias,
            residual=residual,
            output_final_state=output_final_state,
            activation=activation,
            cu_seqlens=cu_seqlens,
        )

    if cp_context is not None:
        assert initial_state is None, "Initial state is not supported for CP"
        assert output_final_state is False, "Output final state is not supported for CP"
        output = causal_conv1d_cp(
            x=x,
            weight=weight,
            bias=bias,
            activation=activation,
            chunk_indices=chunk_indices,
            cp_context=cp_context,
        )
        return output, None

    if backend == 'triton':
        y, final_state = CausalConv1dFunction.apply(
            x,
            weight,
            bias,
            residual,
            initial_state,
            output_final_state,
            activation,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_indices,
        )
        return y, final_state
    elif backend == 'mix':
        seq_idx = kwargs.get('seq_idx')
        return fast_causal_conv1d_fn(
            x,
            weight,
            bias,
            residual,
            initial_state,
            output_final_state,
            activation,
            cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            seq_idx=seq_idx,
        )
    elif backend == 'cuda':
        return causal_conv1d_cuda(
            x,
            weight,
            bias,
            residual,
            initial_state,
            output_final_state,
            activation,
            cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            **kwargs,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")
