# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM80 and SM90 TP all-gathers along the last dimension: logits and
Engram.

Some of a decode step's tensors are split by columns across the TP ranks and
all-gathered side by side, every rank's columns of a row next to each other:

* the vocabulary-parallel logits of the target and the DSpark draft model:
  each rank's LM head computes every row over its slice of the vocabulary
  (16,160 BF16 values at TP8) and sampling needs all of it;
* the two Engram layers' embedded hash heads (split by heads) and their
  `wkv` output (split by output columns).

vLLM gathers them with NCCL's ring into rank-major blocks and then copies the
blocks side by side: at 96 rows on 8x A100 about 170 + 60 us for a step's
logits and 35 + 70 us (with their copies) for an Engram layer. Here they go
through the Lamport all-gather of `all_gather.py` laid out side by side,
which writes the gathered rows in place. The kernel uses SM80 instructions
only, so H100 (SM90) takes it too.

`init_column_gathers` builds one `AmpereAllGather` per row size in use
(a mailbox each), collectively, where `supports_column_gathers` holds.
`all_gather_columns` picks the one for a tensor's row size and falls back to
the TP group's all-gather for shapes it does not take (more than
the gather's capacity, another row size, or before `init_column_gathers`).
Every rank makes the same calls, so all take the same path.
"""

from typing import TYPE_CHECKING, cast

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .all_gather import AmpereAllGather
from .all_reduce import FRAGMENT_BYTES, MAX_ROWS

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

# The side-by-side all-gathers by the bytes of a rank's row.
_gathers: dict[int, AmpereAllGather] = {}


def supports_column_gathers(vllm_config: VllmConfig) -> bool:
    """Whether the model gathers its logits and Engram columns with the
    Lamport kernel: on SM80 and SM90 at TP 2, 4 or 8 where vLLM's custom
    all-reduce runs, so the GPUs are fully connected with peer access.
    Collective decisions follow from it, so it holds on every rank or none."""
    if vllm_config.parallel_config.tensor_parallel_size not in (2, 4, 8) or not (
        current_platform.is_device_capability(80)
        or current_platform.is_device_capability(90)
    ):
        return False
    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm
    return comm is not None and not comm.disabled and comm.fully_connected


def column_gathers_ready() -> bool:
    """Whether `init_column_gathers` has built any gather: the target model
    builds them before its DSpark draft model, whose head then shares the
    logits gather (a row size without a gather keeps the TP group's)."""
    return bool(_gathers)


def init_column_gathers(row_bytes: list[int]) -> None:
    """Build the side-by-side all-gathers for rows of these sizes.

    Single-fragment argmax packets support up to 192 rows for DSpark
    verification. Other gathers use `MAX_ROWS`. Sizes that are not whole
    16-byte fragments keep the TP group's all-gather. Every TP rank calls
    this with the same sizes.
    """
    group = get_tp_group()
    for size in row_bytes:
        if size % FRAGMENT_BYTES == 0 and size not in _gathers:
            capacity = 192 if size == FRAGMENT_BYTES else MAX_ROWS
            _gathers[size] = AmpereAllGather(
                group.device_group, size, capacity, group.device, side_by_side=True
            )


def all_gather_columns(x: torch.Tensor) -> torch.Tensor:
    """The TP all-gather of a 2-D `x` along its last dimension, `[rows,
    world * columns]`.

    Args:
        x: This rank's columns of every row.

    """
    gather = _gathers.get(x.shape[-1] * x.element_size()) if x.dim() == 2 else None
    if gather is not None:
        out = gather.gather_columns(x)
        if out is not None:
            return out
    return tensor_model_parallel_all_gather(x)


@triton.jit(do_not_specialize=["vocab_start", "valid_cols"])
def _local_greedy_packet(
    logits,
    packets,
    vocab_start,
    valid_cols,
    row_stride,
    BLOCK: tl.constexpr,
    PREFER_NAN: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(
        logits + row.to(tl.int64) * row_stride + col,
        col < valid_cols,
        -float("inf"),
    ).to(tl.float32)
    is_nan = value != value
    value = tl.where(is_nan, -float("inf"), value)
    best, index = tl.max(value, axis=0, return_indices=True)
    # The Lamport mailbox uses the bit pattern for -0.0 as its sentinel.
    best = tl.where(best == 0.0, 0.0, best)
    tl.store(packets + row * 4, best.to(tl.int32, bitcast=True))
    tl.store(packets + row * 4 + 1, vocab_start + index)
    if PREFER_NAN:
        first_nan = tl.min(tl.where(is_nan, vocab_start + col, 0x7FFFFFFF), axis=0)
        tl.store(packets + row * 4 + 2, first_nan)
    else:
        tl.store(packets + row * 4 + 2, 0)
    tl.store(packets + row * 4 + 3, 0)


@triton.jit
def _global_greedy_token(
    packets, tokens, WORLD: tl.constexpr, BLOCK: tl.constexpr, PREFER_NAN: tl.constexpr
):
    row = tl.program_id(0)
    rank = tl.arange(0, BLOCK)
    packet = packets + (row * WORLD + rank) * 4
    bits = tl.load(packet, rank < WORLD, other=0)
    values = tl.where(rank < WORLD, bits.to(tl.float32, bitcast=True), -float("inf"))
    winner = tl.argmax(values, axis=0)
    token = tl.load(packets + (row * WORLD + winner) * 4 + 1)
    if PREFER_NAN:
        first_nan = tl.min(tl.load(packet + 2, rank < WORLD, 0x7FFFFFFF), axis=0)
        token = tl.where(first_nan < 0x7FFFFFFF, first_nan, token)
    tl.store(tokens + row, token.to(tl.int64))


def greedy_token_ids(
    logits: torch.Tensor,
    vocab_start: int,
    valid_cols: int,
    world: int,
    prefer_nan: bool,
) -> torch.Tensor:
    rows, cols = logits.shape
    local = torch.empty((rows, 4), dtype=torch.int32, device=logits.device)
    block = triton.next_power_of_2(cols)
    _local_greedy_packet[(rows,)](
        logits,
        local,
        vocab_start,
        valid_cols,
        logits.stride(0),
        BLOCK=block,
        PREFER_NAN=prefer_nan,
        num_warps=min(32, max(4, block // 1024)),
    )
    gathered = all_gather_columns(local)
    output = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _global_greedy_token[(rows,)](
        gathered,
        output,
        WORLD=world,
        BLOCK=triton.next_power_of_2(world),
        PREFER_NAN=prefer_nan,
        num_warps=1,
    )
    return output


class AmpereLogitsProcessor(LogitsProcessor):
    """`LogitsProcessor` gathering the vocabulary shards with
    `all_gather_columns`."""

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The logits over the whole vocabulary, on every rank."""
        if self.use_all_gather and logits.dim() == 2:
            return all_gather_columns(logits)
        return super()._gather_logits(logits)

    def compute_greedy_token_ids(
        self,
        lm_head: "ParallelLMHead",
        hidden_states: torch.Tensor,
        prefer_nan: bool,
    ) -> torch.Tensor | None:
        if (
            self.logits_as_input
            or lm_head.num_added_embeddings
            or not self.use_all_gather
        ):
            return None
        logits = self.forward(lm_head, hidden_states, skip_gather=True)
        assert logits is not None
        if logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            return None
        shard = lm_head.shard_indices
        remaining = self.org_vocab_size - shard.org_vocab_start_index
        valid_cols = max(0, min(shard.num_org_elements, remaining))
        return greedy_token_ids(
            logits, shard.org_vocab_start_index, valid_cols, lm_head.tp_size, prefer_nan
        )
