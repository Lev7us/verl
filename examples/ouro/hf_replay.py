# Copyright 2026 Individual Contributor: Levius-Fubuki
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# SPDX-License-Identifier: Apache-2.0
"""Training forward shared by legacy and plugin checkpoints."""

import torch
from transformers.modeling_outputs import CausalLMOutput

from examples.ouro.model import OuroTrainingModel


class ReplayMixin:
    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if gradient_checkpointing_kwargs not in (None, {}, {"use_reentrant": False}):
            raise ValueError("Ouro replay uses non-reentrant activation checkpointing")
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        execution_depths=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        use_cache=False,
        return_dict=True,
        **kwargs,
    ):
        if use_cache or kwargs:
            raise ValueError("Ouro training replay accepts full sequences, masks and execution_depths only")
        if cu_seqlens_cpu is not None and (
            cu_seqlens is None or not torch.equal(cu_seqlens.cpu(), cu_seqlens_cpu.cpu())
        ):
            raise ValueError("CPU and device cu_seqlens must match")
        if cu_seqlens is not None:
            if (
                input_ids.ndim != 2
                or input_ids.shape[0] != 1
                or attention_mask is not None
                or cu_seqlens.ndim != 1
                or cu_seqlens.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("packed replay requires one packed row and integer cu_seqlens")
            boundaries = cu_seqlens.tolist()
            if (
                len(boundaries) < 2
                or boundaries[0] != 0
                or boundaries[-1] != input_ids.shape[1]
                or any(b <= a for a, b in zip(boundaries, boundaries[1:], strict=False))
            ):
                raise ValueError("cu_seqlens must partition the complete packed row")
            # Re-pad once so every rank invokes each shared FSDP layer the same
            # number of times, even with different local sequence counts. This
            # is a correctness bridge, not a fused variable-length kernel.
            lengths = [b - a for a, b in zip(boundaries, boundaries[1:], strict=False)]

            def padded(value, fill):
                if value is None:
                    return None
                if value.shape != input_ids.shape:
                    raise ValueError("packed metadata must match input_ids shape")
                return torch.nn.utils.rnn.pad_sequence(value[0].split(lengths), batch_first=True, padding_value=fill)

            dense_ids = padded(input_ids, 0)
            mask = (
                torch.arange(max(lengths), device=input_ids.device)[None]
                < torch.tensor(lengths, device=input_ids.device)[:, None]
            )
            output = OuroTrainingModel.forward(
                self,
                dense_ids,
                attention_mask=mask,
                position_ids=padded(position_ids, 0),
                execution_depths=padded(execution_depths, 1),
            )
            packed = output.logits[mask].unsqueeze(0)
            return CausalLMOutput(logits=packed) if return_dict else (packed,)
        output = OuroTrainingModel.forward(
            self, input_ids, attention_mask=attention_mask, position_ids=position_ids, execution_depths=execution_depths
        )
        return CausalLMOutput(logits=output.logits) if return_dict else (output.logits,)
