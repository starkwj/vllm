# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only per-channel FP8 (Marlin W8A16) LM head copy for SM80 DSpark drafting.

Target verification keeps the original BF16 `lm_head`, so the target output
distribution is unchanged while low-batch DSpark draft logit projections read
half the weight bytes.
"""

from __future__ import annotations

import torch

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_workspace,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    fp8_fused_exponent_bias_into_scales,
)
from vllm.utils.math_utils import round_up

_FP8_MAX = 448.0
_QUANT_CHUNK_ROWS = 8192
# On SM80 TP8 (N=16160, K=5120), Marlin W8A16 beats BF16 cuBLAS up to M=60
# (1.36x-1.87x for M=5..40) and loses by M=80.
DRAFT_HEAD_FP8_MAX_ROWS = 60


class MarlinFp8DraftHead:
    """Marlin W8A16 per-channel FP8 projection `[M, K] -> [M, N]`."""

    def __init__(self, weight: torch.Tensor) -> None:
        assert weight.ndim == 2
        n, k = weight.shape
        if k % 128 != 0:
            raise ValueError(f"MarlinFp8DraftHead requires K % 128 == 0, got K={k}")
        if weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"MarlinFp8DraftHead requires bf16/fp16 weight, got {weight.dtype}"
            )
        padded_n = round_up(n, 64)
        self.size_n = n
        self.padded_n = padded_n
        self.size_k = k
        self.dtype = weight.dtype

        q = torch.zeros((padded_n, k), dtype=torch.float8_e4m3fn, device=weight.device)
        scale = torch.ones((padded_n,), dtype=weight.dtype, device=weight.device)
        for start in range(0, n, _QUANT_CHUNK_ROWS):
            end = min(n, start + _QUANT_CHUNK_ROWS)
            w = weight[start:end].float()
            amax = w.abs().amax(dim=1).clamp_min(1e-12)
            sc = (amax / _FP8_MAX).to(weight.dtype)
            sc = torch.where(sc == 0, torch.ones_like(sc), sc)
            q[start:end] = (
                (w / sc.float()[:, None])
                .clamp_(-_FP8_MAX, _FP8_MAX)
                .to(torch.float8_e4m3fn)
            )
            scale[start:end] = sc
            del w

        packed = q.view(torch.int32).T.contiguous()
        del q
        self.qweight = ops.gptq_marlin_repack(
            b_q_weight=packed, size_k=k, size_n=padded_n, num_bits=8
        )
        del packed
        permuted = marlin_permute_scales(
            s=scale.view(1, padded_n), size_k=k, size_n=padded_n, group_size=-1
        )
        self.scale = fp8_fused_exponent_bias_into_scales(permuted)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = apply_fp8_marlin_linear(
            input=x,
            weight=self.qweight,
            weight_scale=self.scale,
            workspace=get_marlin_workspace(x.device),
            size_n=self.padded_n,
            size_k=self.size_k,
            bias=None,
        )
        if self.padded_n != self.size_n:
            out = out[:, : self.size_n].contiguous()
        return out
