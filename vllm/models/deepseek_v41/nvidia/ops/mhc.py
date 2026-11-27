# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch DSV4.1 mHC operations and overlap coefficient generation."""

from functools import partial
from typing import TYPE_CHECKING, cast

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_fused_post_pre_delayed_tilelang,
    mhc_post_tilelang,
)
from vllm.model_executor.kernels.mhc.triton import (
    mhc_post_collapse_stage1_triton,
    mhc_post_collapse_stage2_triton,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import is_deep_gemm_supported

from .mega_mhc import (
    can_use_mega_mhc,
    mhc_shifted_post_pre_deep_gemm,
)

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    from .cute_dsl import AllReduceMHC

logger = init_logger(__name__)

# GB200 TP4/FlashInfer improves through 16 tokens; larger screens tie or regress.
MHC_OVERLAP_MAX_TOKENS = 16
# SM80 split-H post+collapse+norm + overlapped TileLang projection improves
# through 256 tokens (measured -1.3% to -5.5% across 6..256 tokens on 8x A100).
SM80_MHC_OVERLAP_MAX_TOKENS = 256

# The fused all-reduce + mHC kernel of the overlap path, built once by
# init_mhc_all_reduce.
_all_reduce_mhc: "AllReduceMHC | None" = None
_sm80_overlap_warmed: set[tuple] = set()


def mhc_overlap_max_tokens() -> int:
    """Maximum token count eligible for mHC stream overlap on this GPU."""
    if current_platform.is_device_capability(80):
        return SM80_MHC_OVERLAP_MAX_TOKENS
    return MHC_OVERLAP_MAX_TOKENS


def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:
    """Check kernel requirements and safety of sharing the coefficient stream."""
    config = vllm_config.model_config.hf_config
    if vllm_config.parallel_config.use_ubatching:
        return False
    # DeepGEMM's prenorm kernel requires K % 64 == 0, N % 8 == 0, and N <= 32.
    mix_size = config.hc_mult * (config.hc_mult + 2)
    if (
        current_platform.is_device_capability_family(100)
        and is_deep_gemm_supported()
        and config.hidden_size % 64 == 0
        and 0 < mix_size <= 32
        and mix_size % 8 == 0
    ):
        return True
    return (
        current_platform.is_device_capability(80)
        and not envs.VLLM_BATCH_INVARIANT
        and config.hc_mult == 4
        and config.hidden_size % 512 == 0
    )


def warmup_sm80_mhc_overlap(
    device: torch.device,
    hidden_size: int,
    hc_mult: int,
    rms_eps: float,
    hc_eps: float,
    hc_post_alpha: float,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    norm_weight_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Ensure SM80 mHC overlap kernels are compiled before CUDA graph capture."""
    key = (
        device,
        hidden_size,
        hc_mult,
        rms_eps,
        hc_eps,
        hc_post_alpha,
        hc_sinkhorn_iters,
        norm_eps,
        norm_weight_dtype,
    )
    if key in _sm80_overlap_warmed:
        return
    from vllm.model_executor.kernels.mhc.tilelang_kernels import (
        _HC_PRENORM_GEMM_TILELANG_KERNEL,
        mhc_overlap_sm80_prenorm_config,
    )
    from vllm.model_executor.kernels.mhc.triton import (
        MHC_POST_COLLAPSE_STAGE1_KERNEL,
        MHC_POST_COLLAPSE_STAGE2_KERNEL,
    )
    from vllm.model_executor.kernels.mhc.warmup import MHC_PRE_NORM_KERNEL

    mix_size = hc_mult * (hc_mult + 2)
    hc_hidden = hc_mult * hidden_size
    tile_n, splits, n_thr = mhc_overlap_sm80_prenorm_config(hidden_size, hc_mult)
    x = torch.zeros((1, hidden_size), device=device, dtype=torch.bfloat16)
    res = torch.zeros((1, hc_mult, hidden_size), device=device, dtype=torch.bfloat16)
    post = torch.ones((1, hc_mult), device=device, dtype=torch.float32)
    comb = torch.ones((1, hc_mult * hc_mult), device=device, dtype=torch.float32)
    pre = torch.ones((1, hc_mult), device=device, dtype=torch.float32)
    nw = torch.ones((hidden_size,), device=device, dtype=norm_weight_dtype)
    hc_scale = torch.ones((3,), device=device, dtype=torch.float32)
    hc_base = torch.zeros((mix_size,), device=device, dtype=torch.float32)
    fn_full = torch.zeros((mix_size, hc_hidden), device=device, dtype=torch.float32)
    fn_bcast = torch.zeros((mix_size, hidden_size), device=device, dtype=torch.float32)

    for block_h in (256, 512):
        if hidden_size % block_h != 0:
            continue
        sh = hidden_size // block_h
        psum = torch.zeros((1, sh), device=device, dtype=torch.float32)
        for write_aux in (False, True):
            MHC_POST_COLLAPSE_STAGE1_KERNEL(
                x,
                res,
                post,
                comb.view(1, hc_mult, hc_mult),
                pre,
                res,
                x,
                x,
                psum,
                block_h=block_h,
                write_aux=write_aux,
            )
        MHC_POST_COLLAPSE_STAGE2_KERNEL(x, nw, psum, x, norm_eps, block_h=block_h)

    mix_b = torch.empty((1, 1, mix_size), device=device, dtype=torch.float32)
    sqr_b = torch.empty((1, 1), device=device, dtype=torch.float32)
    _HC_PRENORM_GEMM_TILELANG_KERNEL(x, fn_bcast, mix_b, sqr_b, hidden_size, 1)

    mix_f = torch.empty((splits, 1, mix_size), device=device, dtype=torch.float32)
    sqr_f = torch.empty((splits, 1), device=device, dtype=torch.float32)
    _HC_PRENORM_GEMM_TILELANG_KERNEL(
        res.view(1, hc_hidden),
        fn_full,
        mix_f,
        sqr_f,
        hc_hidden,
        1,
        tile_n=tile_n,
        n_thr=n_thr,
        n_splits=splits,
    )

    for rms_numel, use_pre_mix_in, mix_t, sqr_t in (
        (hidden_size, False, mix_b, sqr_b),
        (hc_hidden, False, mix_f, sqr_f),
        (hc_hidden, True, mix_f, sqr_f),
    ):
        for split_mode in ("stats", "input"):
            MHC_PRE_NORM_KERNEL(
                mix_t,
                sqr_t,
                hc_scale,
                hc_base,
                res,
                post,
                comb,
                x,
                nw,
                pre,
                pre,
                x,
                hidden_size=hidden_size,
                rms_eps=rms_eps,
                hc_pre_eps=hc_eps,
                hc_sinkhorn_eps=hc_eps,
                hc_post_mult_value=hc_post_alpha,
                sinkhorn_repeat=hc_sinkhorn_iters,
                norm_eps=norm_eps,
                hc_mult=hc_mult,
                use_pre_mix_in=use_pre_mix_in,
                save_pre_mix=True,
                rms_numel=rms_numel,
                split_mode=split_mode,
            )
    _sm80_overlap_warmed.add(key)


def supports_mhc_all_reduce(vllm_config: VllmConfig) -> bool:
    parallel = vllm_config.parallel_config
    config = vllm_config.model_config.hf_config
    if (
        parallel.tensor_parallel_size != 4
        or parallel.enable_expert_parallel
        or config.hidden_size != 5120
        or config.hc_mult != 4
    ):
        return False
    # The custom all-reduce's MNNVL buffers succeed exactly when NVLink
    # multicast does, which the fused kernel's own mailbox needs too.
    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm
    return comm is not None and bool(comm.mnnvl_lamport_ag_multicast_ptr)


def init_mhc_all_reduce(vllm_config: VllmConfig) -> None:
    """Build the fused all-reduce + mHC kernel the overlap path reduces with.

    Collective over the TP group, so every rank must call it, and only when
    ``supports_mhc_all_reduce`` holds.
    """
    global _all_reduce_mhc
    from .cute_dsl import AllReduceMHC

    config = vllm_config.model_config.hf_config
    _all_reduce_mhc = AllReduceMHC(
        hidden_size=config.hidden_size,
        hc_mult=config.hc_mult,
        max_num_tokens=MHC_OVERLAP_MAX_TOKENS,
        top_k=config.num_experts_per_tok,
        device=current_platform.current_device(),
    )
    logger.info_once(
        "DSV4.1 mHC: CuTe DSL Lamport all-reduce fused with mHC for up to %d tokens.",
        MHC_OVERLAP_MAX_TOKENS,
    )


def mhc_pre_delayed_overlap(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    stream: torch.cuda.Stream,
    layer_input: torch.Tensor | None = None,
    fork_stream: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare the input on the caller stream and coefficients on another stream.

    Returns post mix, residual mix, normalized input, and next pre-mix. Only the
    input is ready on the caller stream; join stream before using coefficients.
    The caller must retain the weights and coefficient outputs until the join.
    """
    from vllm.model_executor.kernels.mhc.warmup import (
        MHC_PRE_NORM_KERNEL,
        compute_mhc_pre_num_splits,
    )

    n, hc, hidden = residual.shape
    assert residual.is_contiguous() and residual.dtype == torch.bfloat16
    assert norm_weight is not None
    if x is None:
        x = residual.view(n, hc * hidden)
    assert x.is_contiguous()
    post = torch.empty((n, hc), device=residual.device, dtype=torch.float32)
    comb = torch.empty((n, hc * hc), device=residual.device, dtype=torch.float32)
    next_pre = torch.empty_like(post)
    compute_input = layer_input is None
    if layer_input is None:
        layer_input = torch.empty(
            (n, hidden), device=residual.device, dtype=torch.bfloat16
        )
    outputs = post.unsqueeze(-1), comb.view(n, hc, hc), layer_input, next_pre
    if n == 0:
        return outputs
    use_deep_gemm = is_deep_gemm_supported()
    if use_deep_gemm:
        from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

        splits = compute_mhc_pre_num_splits(x.shape[1], n)
        tile_n = n_thr = 0
    else:
        from vllm.model_executor.kernels.mhc.tilelang_kernels import (
            _HC_PRENORM_GEMM_TILELANG_KERNEL,
            mhc_overlap_sm80_prenorm_config,
        )

        if x.shape[1] == hc * hidden:
            tile_n, splits, n_thr = mhc_overlap_sm80_prenorm_config(hidden, hc)
        else:
            tile_n, splits, n_thr = 12, 1, 512
    mix = torch.empty(
        (splits, n, hc * (hc + 2)), device=residual.device, dtype=torch.float32
    )
    sqr = torch.empty((splits, n), device=residual.device, dtype=torch.float32)
    epilogue = partial(
        MHC_PRE_NORM_KERNEL,
        mix,
        sqr,
        hc_scale,
        hc_base,
        residual,
        post,
        comb,
        layer_input,
        norm_weight,
        pre_mix if pre_mix is not None else post,
        next_pre,
        layer_input,  # Unused aux output in split modes.
        hidden_size=hidden,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
        hc_mult=hc,
        use_pre_mix_in=pre_mix is not None,
        save_pre_mix=True,
        rms_numel=x.shape[1],
    )
    main = torch.cuda.current_stream()
    # Prioritize input readiness for small batches before releasing statistics.
    if compute_input and (not use_deep_gemm or n <= 8):
        epilogue(split_mode="input")
    if fork_stream:
        stream.wait_stream(main)
    with torch.cuda.stream(stream):
        if use_deep_gemm:
            tf32_hc_prenorm_gemm(x, fn, mix, sqr, splits)
        elif splits > 1:
            _HC_PRENORM_GEMM_TILELANG_KERNEL(
                x,
                fn,
                mix,
                sqr,
                x.shape[1],
                1,
                tile_n=tile_n,
                n_thr=n_thr,
                n_splits=splits,
            )
        else:
            _HC_PRENORM_GEMM_TILELANG_KERNEL(x, fn, mix, sqr, x.shape[1], 1)
        epilogue(split_mode="stats")
    for tensor in (x, mix, sqr):
        tensor.record_stream(stream)
    if compute_input and use_deep_gemm and n > 8:
        epilogue(split_mode="input")
    return outputs


def mhc_shifted_post_pre(
    x: torch.Tensor | MoEOutput,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    capture_aux: bool = False,
    *,
    stream: torch.cuda.Stream | None = None,
    reduce_results: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Dispatch shifted post/pre to overlap, Mega-mHC, or fused TileLang.

    A MoE output left unfinalized is finalized inside the fused all-reduce.
    When stream is supplied, join it before consuming the returned coefficients.
    """
    layer_input = None
    if isinstance(x, MoEOutput):
        assert _all_reduce_mhc is not None, "init_mhc_all_reduce was not called"
        assert pre_mix is not None and norm_weight is not None
        routed = x.routed
        assert isinstance(routed, UnfinalizedMoEOutput)
        assert x.shared_output is not None
        residual, layer_input = _all_reduce_mhc.finalize(
            routed.gemm2_permuted,
            routed.expert_weights,
            routed.expanded_idx_to_permuted_idx,
            x.shared_output,
            residual,
            post_layer_mix,
            comb_res_mix,
            pre_mix,
            norm_weight,
            norm_eps,
        )
        if stream is None:
            # Outside FULL graphs, compute the next mixes inline.
            stream = torch.cuda.current_stream()
    elif reduce_results:
        if stream is not None and 0 < x.shape[0] <= MHC_OVERLAP_MAX_TOKENS:
            assert _all_reduce_mhc is not None, "init_mhc_all_reduce was not called"
            assert pre_mix is not None and norm_weight is not None
            residual, layer_input = _all_reduce_mhc(
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                norm_eps,
            )
        else:
            x = get_tp_group().all_reduce(x)
    if stream is not None:
        if (
            layer_input is None
            and not is_deep_gemm_supported()
            and isinstance(x, torch.Tensor)
            and pre_mix is not None
            and norm_weight is not None
            and residual.shape[1] == 4
            and residual.shape[2] % 512 == 0
            and 0 < residual.shape[0] <= mhc_overlap_max_tokens()
        ):
            residual, col_buf, psum, aux, block_h = mhc_post_collapse_stage1_triton(
                residual,
                x,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                capture_aux=capture_aux,
            )
            # Fork right after stage 1 so the prenorm GEMM reads the updated
            # residual while it is still hot in L2 and overlaps with stage 2.
            stream.wait_stream(torch.cuda.current_stream())
            layer_input = mhc_post_collapse_stage2_triton(
                col_buf, norm_weight, psum, norm_eps, block_h
            )
            pre_outputs = mhc_pre_delayed_overlap(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                pre_mix=pre_mix,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                stream=stream,
                layer_input=layer_input,
                fork_stream=False,
            )
            return residual, *pre_outputs, aux

        if layer_input is None:
            assert isinstance(x, torch.Tensor)
            residual = mhc_post_tilelang(x, residual, post_layer_mix, comb_res_mix)
        aux = (
            residual.mean(dim=1)
            if capture_aux
            else residual.new_empty(0, residual.shape[-1])
        )
        pre_outputs = mhc_pre_delayed_overlap(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix=pre_mix,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            stream=stream,
            layer_input=layer_input,
        )
        return residual, *pre_outputs, aux

    assert isinstance(x, torch.Tensor)
    if can_use_mega_mhc(x, residual, pre_mix, norm_weight, capture_aux):
        assert pre_mix is not None and norm_weight is not None
        outputs = mhc_shifted_post_pre_deep_gemm(
            x,
            residual,
            pre_mix,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_post_mult_value,
            hc_sinkhorn_eps,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
        )
        return *outputs, x.new_empty(0, x.shape[1])

    return mhc_fused_post_pre_delayed_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        capture_aux=capture_aux,
    )


@triton.jit
def _hc_expand_kernel(
    x,
    out,
    numel,
    H: tl.constexpr,
    N: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STRIDE_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < numel
    row = index // H
    col = index % H
    value = tl.load(x + row * STRIDE_M + col * STRIDE_H, mask=mask, other=0)
    for stream in tl.static_range(N):
        tl.store(out + (row * N + stream) * H + col, value, mask=mask)


def hc_expand(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """``x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()``, reading
    ``x`` once instead of once per copy."""
    m, h = x.shape
    out = x.new_empty(m, hc_mult, h)
    if out.numel():
        _hc_expand_kernel[(triton.cdiv(m * h, 1024),)](
            x, out, m * h, h, hc_mult, *x.stride(), BLOCK=1024, num_warps=4
        )
    return out
