# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    gather_draft_sampled,
)


@triton.jit
def _verify_greedy_ids(
    target,
    draft,
    offsets,
    sampled,
    counts,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    begin = tl.load(offsets + req)
    size = tl.load(offsets + req + 1) - begin
    step = tl.arange(0, BLOCK)
    target_id = tl.load(target + begin + step, step < size, 0)
    draft_id = tl.load(draft + begin + step + 1, step + 1 < size, -1)
    match = (step + 1 < size) & (draft_id >= 0) & (target_id == draft_id)
    count = tl.minimum(tl.min(tl.where(match, BLOCK, step), axis=0) + 1, size)
    tl.store(sampled + req * STRIDE + step, target_id, step < count)
    tl.store(counts + req, count)


def try_sample_sharded_greedy(
    compute_token_ids: Callable[[torch.Tensor, bool], torch.Tensor | None],
    hidden_states: torch.Tensor,
    batch: InputBatch,
    sampler: Sampler | None,
    rejection_sampler: RejectionSampler | None,
) -> SamplerOutput | None:
    if (
        type(sampler) is not Sampler
        or not batch.num_reqs
        or not batch.logits_indices.numel()
        or sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
    ):
        return None

    idx = batch.idx_mapping_np
    if (
        np.any(sampler.needs_logits_processing[idx])
        or np.any(sampler.sampling_states.temperature.np[idx] != 0)
        or sampler.get_logprobs_dims(idx) is not None
    ):
        return None

    verify = batch.num_draft_tokens > 0 and rejection_sampler is not None
    if verify:
        assert rejection_sampler is not None
        if (
            type(rejection_sampler) is not RejectionSampler
            or rejection_sampler.watermark_key is not None
            or rejection_sampler.synthetic_conditional_rates is not None
            or rejection_sampler.fly_window_size > 0
            or rejection_sampler.use_block_verification
        ):
            return None
    elif batch.logits_indices.numel() != batch.num_reqs:
        return None

    tokens = compute_token_ids(hidden_states, not verify)
    if tokens is None:
        return None

    prefill_len = sampler.req_states.prefill_len.gpu
    if verify:
        assert rejection_sampler is not None
        draft, _ = gather_draft_sampled(
            batch.input_ids,
            batch.positions,
            batch.logits_indices,
            batch.expanded_idx_mapping,
            batch.expanded_local_pos,
            prefill_len,
        )
        width = rejection_sampler.num_speculative_steps + 1
        sampled = tokens.new_empty((batch.num_reqs, width))
        counts = batch.seq_lens.new_empty(batch.num_reqs)
        _verify_greedy_ids[(batch.num_reqs,)](
            tokens,
            draft,
            batch.cu_num_logits,
            sampled,
            counts,
            STRIDE=width,
            BLOCK=triton.next_power_of_2(width),
            num_warps=1,
        )
    else:
        sampled = tokens.view(-1, 1)
        counts = batch.seq_lens.new_ones(batch.num_reqs)
    counts, rejected = get_num_sampled_and_rejected(
        counts,
        batch.seq_lens,
        batch.cu_num_logits,
        batch.idx_mapping,
        prefill_len,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=counts,
        num_rejected=rejected,
    )
