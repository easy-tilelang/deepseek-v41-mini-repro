from typing import Any

from torch import Tensor


def act_quant(
    x: Tensor,
    block_size: int = ...,
    scale_fmt: Any = ...,
    scale_dtype: Any = ...,
    inplace: bool = ...,
) -> Any: ...


def fp4_act_quant(
    x: Tensor,
    block_size: int = ...,
    inplace: bool = ...,
    scale_dtype: Any = ...,
) -> Any: ...


def fp8_gemm(
    a: Tensor,
    a_s: Tensor,
    b: Tensor,
    b_s: Tensor,
    scale_dtype: Any = ...,
    block_size: int = ...,
) -> Tensor: ...


def fp4_gemm(
    a: Tensor,
    a_s: Tensor,
    b: Tensor,
    b_s: Tensor,
    scale_dtype: Any = ...,
    act_block_size: int = ...,
) -> Tensor: ...


def hc_split_sinkhorn(
    mixes: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int = ...,
    sinkhorn_iters: int = ...,
    eps: float = ...,
) -> Any: ...


def sparse_attn(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    softmax_scale: float,
) -> Tensor: ...
