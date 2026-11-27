# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_TOPK = 6
_SM80_FUSED_GATE_MAX_TOKENS = 64
_SM80_FUSED_GATE_SPLIT_K = 8
_SM80_FUSED_GATE_BLOCK_N = 32
_SM80_FUSED_GATE_BLOCK_K = 128

# Adapted from:
# https://github.com/sgl-project/sglang/blob/main/python/sglang/jit_kernel/moe_fused_gate.py


def can_use_dsv4_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    indices_dtype: torch.dtype,
) -> bool:
    return (
        current_platform.is_cuda()
        and gating_output.dtype == torch.float32
        and gating_output.ndim == 2
        and gating_output.shape[1] in (256, 384)
        and gating_output.is_contiguous()
        and correction_bias is not None
        and correction_bias.dtype == torch.float32
        and correction_bias.shape == (gating_output.shape[1],)
        and correction_bias.is_contiguous()
        and topk == _TOPK
        and renormalize
        and indices_dtype in (torch.int32, torch.int64)
    )


if current_platform.is_cuda():

    @triton.jit
    def _dsv4_topk_kernel(
        gating_output_ptr,
        correction_bias_ptr,
        is_padding_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        routed_scaling_factor,
        input_ids_ptr,
        bias_vl_ptr,
        image_sentinel_lo,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_PADDING: tl.constexpr,
        HAS_VL: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        row = tl.program_id(0)
        expert_offsets = tl.arange(0, BLOCK_N)
        expert_mask = expert_offsets < NUM_EXPERTS
        bias = tl.load(
            correction_bias_ptr + expert_offsets, mask=expert_mask, other=0.0
        ).to(tl.float32)
        if HAS_VL:
            # Image tokens carry five consecutive in-vocab sentinel ids
            # starting at image_sentinel_lo and use bias_vl for expert
            # selection instead of the regular correction bias. Ids above the
            # sentinel block are regular special tokens and must not match.
            token_id = tl.load(input_ids_ptr + row).to(tl.int64)
            bias_vl = tl.load(
                bias_vl_ptr + expert_offsets, mask=expert_mask, other=0.0
            ).to(tl.float32)
            is_image = (token_id >= image_sentinel_lo) & (
                token_id < image_sentinel_lo + 5
            )
            bias = tl.where(is_image, bias_vl, bias)

        if launch_pdl:
            tl.extra.cuda.gdc_wait()

        logits = tl.load(
            gating_output_ptr + row * NUM_EXPERTS + expert_offsets,
            mask=expert_mask,
            other=0.0,
        ).to(tl.float32)
        weights = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
        current = tl.where(expert_mask, weights + bias, -float("inf"))
        current = tl.where(current == current, current, -1e30)

        topk_offsets = tl.arange(0, 8)
        selected_weights = tl.zeros([8], dtype=tl.float32)
        selected_ids = tl.zeros([8], dtype=tl.int32)
        for slot in tl.static_range(6):
            max_value = tl.max(current, axis=0)
            candidate = tl.where(current == max_value, expert_offsets, NUM_EXPERTS)
            expert_id = tl.min(candidate, axis=0).to(tl.int32)
            selected_weight = tl.sum(
                tl.where(expert_offsets == expert_id, weights, 0.0), axis=0
            )
            is_slot = topk_offsets == slot
            selected_weights = tl.where(is_slot, selected_weight, selected_weights)
            selected_ids = tl.where(is_slot, expert_id, selected_ids)
            current = tl.where(expert_offsets == expert_id, -float("inf"), current)

        weight_sum = tl.sum(selected_weights, axis=0)
        selected_weights *= routed_scaling_factor / tl.where(
            weight_sum > 0.0, weight_sum, 1.0
        )
        output_mask = topk_offsets < 6
        output_offsets = row * 6 + topk_offsets

        if HAS_PADDING:
            is_padding = tl.load(is_padding_ptr + row)
            selected_weights = tl.where(is_padding, 0.0, selected_weights)
            selected_ids = tl.where(is_padding, -1, selected_ids)

        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

        tl.store(topk_weights_ptr + output_offsets, selected_weights, mask=output_mask)
        tl.store(topk_ids_ptr + output_offsets, selected_ids, mask=output_mask)


def dsv4_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_experts = gating_output.shape
    if is_padding is not None:
        assert is_padding.dtype == torch.bool
        assert is_padding.shape == (num_tokens,)
        assert is_padding.device == gating_output.device
        assert is_padding.is_contiguous()
        assert indices_dtype in (torch.int32, torch.int64), (
            "Padding requires a signed indices dtype for the -1 sentinel."
        )
    has_vl = bias_vl is not None and image_sentinel_lo > 0
    if bias_vl is not None:
        assert input_ids is not None, "bias_vl routing requires input_ids"
        assert bias_vl.dtype == torch.float32 and bias_vl.is_contiguous()
        assert bias_vl.shape == (num_experts,)
        assert input_ids.is_contiguous()
    shape = (num_tokens, _TOPK)
    topk_weights = gating_output.new_empty(shape, dtype=torch.float32)
    topk_ids = gating_output.new_empty(shape, dtype=indices_dtype)
    if num_tokens > 0:
        _dsv4_topk_kernel[(num_tokens,)](
            gating_output,
            correction_bias,
            is_padding,
            topk_weights,
            topk_ids,
            routed_scaling_factor,
            input_ids,
            bias_vl,
            image_sentinel_lo,
            NUM_EXPERTS=num_experts,
            BLOCK_N=triton.next_power_of_2(num_experts),
            HAS_PADDING=is_padding is not None,
            HAS_VL=has_vl,
            num_warps=1,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return topk_weights, topk_ids


if current_platform.is_cuda():

    @triton.jit
    def _gate_gemm_splitk_sm80_kernel(
        x_ptr,
        w_ptr,
        part_ptr,
        M,
        stride_wn,
        stride_wk,
        K: tl.constexpr,
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_m = tl.program_id(2)
        k_per_split = K // SPLIT_K
        k_start = pid_s * k_per_split
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, k_per_split, BLOCK_K):
            kk = k_start + k0 + offs_k
            xv = tl.load(
                x_ptr + offs_m[:, None] * K + kk[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            wv = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + kk[None, :] * stride_wk,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc += tl.dot(xv, tl.trans(wv))
        tl.store(
            part_ptr + pid_s * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _dsv4_topk_from_partials_sm80_kernel(
        part_ptr,
        correction_bias_ptr,
        is_padding_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        routed_scaling_factor,
        input_ids_ptr,
        bias_vl_ptr,
        image_sentinel_lo,
        M,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_PADDING: tl.constexpr,
        HAS_VL: tl.constexpr,
    ):
        row = tl.program_id(0)
        expert_offsets = tl.arange(0, BLOCK_N)
        expert_mask = expert_offsets < NUM_EXPERTS
        bias = tl.load(
            correction_bias_ptr + expert_offsets, mask=expert_mask, other=0.0
        ).to(tl.float32)
        if HAS_VL:
            token_id = tl.load(input_ids_ptr + row).to(tl.int64)
            bias_vl = tl.load(
                bias_vl_ptr + expert_offsets, mask=expert_mask, other=0.0
            ).to(tl.float32)
            is_image = (token_id >= image_sentinel_lo) & (
                token_id < image_sentinel_lo + 5
            )
            bias = tl.where(is_image, bias_vl, bias)

        logits = tl.zeros([BLOCK_N], dtype=tl.float32)
        stride_s = M * NUM_EXPERTS
        base = row * NUM_EXPERTS + expert_offsets
        for s in tl.static_range(SPLIT_K):
            logits += tl.load(
                part_ptr + s * stride_s + base, mask=expert_mask, other=0.0
            )
        weights = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
        current = tl.where(expert_mask, weights + bias, -float("inf"))
        current = tl.where(current == current, current, -1e30)

        topk_offsets = tl.arange(0, 8)
        selected_weights = tl.zeros([8], dtype=tl.float32)
        selected_ids = tl.zeros([8], dtype=tl.int32)
        for slot in tl.static_range(6):
            max_value = tl.max(current, axis=0)
            candidate = tl.where(current == max_value, expert_offsets, NUM_EXPERTS)
            expert_id = tl.min(candidate, axis=0).to(tl.int32)
            selected_weight = tl.sum(
                tl.where(expert_offsets == expert_id, weights, 0.0), axis=0
            )
            is_slot = topk_offsets == slot
            selected_weights = tl.where(is_slot, selected_weight, selected_weights)
            selected_ids = tl.where(is_slot, expert_id, selected_ids)
            current = tl.where(expert_offsets == expert_id, -float("inf"), current)

        weight_sum = tl.sum(selected_weights, axis=0)
        selected_weights *= routed_scaling_factor / tl.where(
            weight_sum > 0.0, weight_sum, 1.0
        )
        output_mask = topk_offsets < 6
        output_offsets = row * 6 + topk_offsets

        if HAS_PADDING:
            is_padding = tl.load(is_padding_ptr + row)
            selected_weights = tl.where(is_padding, 0.0, selected_weights)
            selected_ids = tl.where(is_padding, -1, selected_ids)

        tl.store(topk_weights_ptr + output_offsets, selected_weights, mask=output_mask)
        tl.store(topk_ids_ptr + output_offsets, selected_ids, mask=output_mask)


def can_use_sm80_fused_gate_dsv4_topk(
    hidden_states: torch.Tensor,
    gate: torch.nn.Module | None,
    router: object,
    indices_dtype: torch.dtype,
    input_ids: torch.Tensor | None = None,
) -> bool:
    if (
        not current_platform.is_device_capability(80)
        or envs.VLLM_BATCH_INVARIANT
        or torch.compiler.is_compiling()
        or gate is None
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or not hidden_states.is_contiguous()
        or not (0 < hidden_states.shape[0] <= _SM80_FUSED_GATE_MAX_TOKENS)
        or indices_dtype not in (torch.int32, torch.int64)
    ):
        return False

    if (
        not getattr(gate, "is_unquantized", False)
        or getattr(gate, "bias", None) is not None
        or getattr(gate, "out_dtype", None) != torch.float32
        or gate._forward_hooks
        or gate._forward_pre_hooks
    ):
        return False

    weight = getattr(gate, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or weight.shape[0] not in (256, 384)
        or weight.shape[1] != hidden_states.shape[1]
        or weight.shape[1] % (_SM80_FUSED_GATE_SPLIT_K * _SM80_FUSED_GATE_BLOCK_K) != 0
    ):
        return False

    if (
        type(router).__name__ != "FusedTopKBiasRouter"
        or getattr(router, "scoring_func", None) != "sqrtsoftplus"
        or getattr(router, "top_k", None) != _TOPK
        or not getattr(router, "renormalize", False)
        or getattr(router, "_hash_indices_table", None) is not None
        or getattr(router, "num_fused_shared_experts", 0) != 0
        or getattr(router, "eplb_state", None) is not None
        or getattr(router, "capture_fn", None) is not None
        or getattr(router, "_routing_replay_out", None) is not None
    ):
        return False

    bias = getattr(router, "e_score_correction_bias", None)
    if (
        not isinstance(bias, torch.Tensor)
        or bias.dtype != torch.float32
        or bias.shape != (weight.shape[0],)
        or not bias.is_contiguous()
    ):
        return False

    bias_vl = getattr(router, "bias_vl", None)
    return bias_vl is None or (
        input_ids is not None
        and input_ids.is_contiguous()
        and bias_vl.dtype == torch.float32
        and bias_vl.is_contiguous()
        and bias_vl.shape == (weight.shape[0],)
    )


def sm80_fused_gate_dsv4_topk(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, hidden_size = hidden_states.shape
    num_experts = weight.shape[0]
    if num_tokens <= 32:
        block_m = 16 if num_tokens <= 16 else 32
        block_n = _SM80_FUSED_GATE_BLOCK_N
        block_k = _SM80_FUSED_GATE_BLOCK_K
    else:
        block_m = 32
        block_n = 64
        block_k = 64
    partials = torch.empty(
        (_SM80_FUSED_GATE_SPLIT_K, num_tokens, num_experts),
        device=hidden_states.device,
        dtype=torch.float32,
    )
    _gate_gemm_splitk_sm80_kernel[
        (
            num_experts // block_n,
            _SM80_FUSED_GATE_SPLIT_K,
            triton.cdiv(num_tokens, block_m),
        )
    ](
        hidden_states,
        weight,
        partials,
        num_tokens,
        weight.stride(0),
        weight.stride(1),
        K=hidden_size,
        N=num_experts,
        SPLIT_K=_SM80_FUSED_GATE_SPLIT_K,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    topk_weights = hidden_states.new_empty((num_tokens, _TOPK), dtype=torch.float32)
    topk_ids = hidden_states.new_empty((num_tokens, _TOPK), dtype=indices_dtype)
    has_vl = bias_vl is not None and image_sentinel_lo > 0
    _dsv4_topk_from_partials_sm80_kernel[(num_tokens,)](
        partials,
        correction_bias,
        is_padding,
        topk_weights,
        topk_ids,
        routed_scaling_factor,
        input_ids,
        bias_vl,
        image_sentinel_lo,
        num_tokens,
        NUM_EXPERTS=num_experts,
        BLOCK_N=triton.next_power_of_2(num_experts),
        SPLIT_K=_SM80_FUSED_GATE_SPLIT_K,
        HAS_PADDING=is_padding is not None,
        HAS_VL=has_vl,
        num_warps=1,
    )
    return topk_weights, topk_ids
