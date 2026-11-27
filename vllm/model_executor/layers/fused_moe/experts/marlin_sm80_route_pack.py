# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton

# Larger sort tiles lose most of the single-warp latency advantage on SM80.
MAX_SM80_ROUTE_PACK_ROUTES = 128
MAX_SM80_MOE_SUM_SHARED_TOKENS = 64


@triton.jit
def _max_int(x, y):
    return tl.maximum(x, y)


@triton.jit
def _route_pack_sm80(
    topk_ptr,
    map_ptr,
    sorted_ptr,
    expert_ptr,
    count_ptr,
    ROUTES: tl.constexpr,
    GLOBAL_EXPERTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
):
    slot = tl.arange(0, BLOCK_R)
    global_id = tl.load(topk_ptr + slot, slot < ROUTES, -1).to(tl.int32)
    in_range = (global_id >= 0) & (global_id < GLOBAL_EXPERTS)
    if HAS_EXPERT_MAP:
        local_id = tl.load(map_ptr + global_id, in_range, -1)
    else:
        local_id = tl.where(in_range, global_id, -1)
    # Sort by (local expert, route slot), with nonlocal and padded routes last.
    key = tl.where(local_id >= 0, local_id * BLOCK_R + slot, 0x7FFF_FFFF)
    packed = tl.sort(key, descending=False)
    expert = packed // BLOCK_R
    valid = packed != 0x7FFF_FFFF

    # Round each expert run to eight rows without sharing state across CTAs.
    previous = tl.gather(expert, tl.maximum(slot - 1, 0), axis=0)
    following = tl.gather(expert, tl.minimum(slot + 1, BLOCK_R - 1), axis=0)
    first = (slot == 0) | (expert != previous)
    last = ((slot == BLOCK_R - 1) | (expert != following)) & valid
    start = tl.associative_scan(tl.where(first, slot, 0), 0, _max_int)
    intra = slot - start
    padding = tl.where(last, (-intra - 1) & 7, 0)
    out = slot + tl.cumsum(padding, axis=0) - padding
    tl.store(sorted_ptr + out, packed % BLOCK_R, valid)
    tl.store(expert_ptr + out // 8, expert, valid & ((intra & 7) == 0))

    lanes = tl.arange(0, 8)
    tl.store(
        sorted_ptr + out[:, None] + lanes[None, :] + 1,
        ROUTES,
        last[:, None] & (lanes[None, :] < padding[:, None]),
    )
    tl.store(count_ptr, tl.sum(valid.to(tl.int32) + padding, axis=0))


def marlin_sm80_route_pack(
    topk_ids: torch.Tensor, num_experts: int, expert_map: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack local routes into Marlin's eight-row blocks on one CTA."""
    routes = topk_ids.numel()
    # Match Marlin's default capacity. Entries past count are never read.
    capacity = min(routes * 8, routes + num_experts * 7)
    sorted_ids = torch.empty(capacity, dtype=torch.int32, device=topk_ids.device)
    experts = torch.empty(
        triton.cdiv(capacity, 8), dtype=torch.int32, device=topk_ids.device
    )
    count = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    _route_pack_sm80[(1,)](
        topk_ids,
        expert_map,
        sorted_ids,
        experts,
        count,
        routes,
        num_experts,
        triton.next_power_of_2(routes),
        HAS_EXPERT_MAP=expert_map is not None,
        num_warps=1,
    )
    return sorted_ids, experts, count


@triton.jit
def _moe_sum_add_shared_sm80_kernel(
    moe_out_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    shared_ptr,
    out_ptr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    offs = blk * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        eid = tl.load(topk_ids_ptr + row * TOPK + k)
        if eid >= 0:
            local_id = tl.load(expert_map_ptr + eid)
            if local_id >= 0:
                acc += tl.load(moe_out_ptr + (row * TOPK + k) * H + offs).to(tl.float32)
    # Match ops.moe_sum (BF16 store) + shared_output add rounding order.
    routed_bf16 = acc.to(tl.bfloat16)
    shared = tl.load(shared_ptr + row * H + offs)
    out = (routed_bf16.to(tl.float32) + shared.to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + row * H + offs, out)


def can_use_sm80_moe_sum_add_shared(
    moe_output: torch.Tensor,
    output: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_output: torch.Tensor | None = None,
) -> bool:
    if (
        moe_output.ndim != 3
        or output.ndim != 2
        or topk_ids.ndim != 2
        or moe_output.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not moe_output.is_contiguous()
        or not output.is_contiguous()
        or not topk_ids.is_contiguous()
    ):
        return False
    num_tokens, topk, hidden_size = moe_output.shape
    if (
        not 0 < num_tokens <= MAX_SM80_MOE_SUM_SHARED_TOKENS
        or topk > 8
        or hidden_size % 512 != 0
        or output.shape != (num_tokens, hidden_size)
        or topk_ids.shape != (num_tokens, topk)
    ):
        return False
    return shared_output is None or (
        shared_output.shape == output.shape
        and shared_output.dtype == torch.bfloat16
        and shared_output.is_contiguous()
    )


def sm80_moe_sum_add_shared(
    moe_output: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    shared_output: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Fuse local top-k MoE reduction with shared-expert addition on SM80."""
    num_tokens, topk, hidden_size = moe_output.shape
    if num_tokens <= 16:
        block_h, num_warps = 128, 8
    elif hidden_size % 1024 == 0:
        block_h, num_warps = 1024, 4
    else:
        block_h, num_warps = 512, 8
    _moe_sum_add_shared_sm80_kernel[(num_tokens, hidden_size // block_h)](
        moe_output,
        topk_ids,
        expert_map,
        shared_output,
        output,
        H=hidden_size,
        TOPK=topk,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
