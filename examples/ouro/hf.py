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
"""Local HF registration for verl; import this module through external_lib.

Loads the standard Ouro physical weights without executing Hub Python code.
The companion OuroFSDPEngine forwards execution_depths from rollout batches.
"""

from dataclasses import asdict, fields

import torch
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from vllm_rlt.layers import RotaryEmbedding
from vllm_rlt.models.ouro import OuroConfig as NativeConfig
from vllm_rlt.models.ouro import OuroForCausalLM as NativeModel

from examples.ouro.hf_replay import ReplayMixin
from examples.ouro.model import replay_backbone


class OuroHFConfig(PretrainedConfig):
    model_type = "ouro"

    def __init__(self, **kwargs):
        native_values = {field.name: kwargs.pop(field.name) for field in fields(NativeConfig) if field.name in kwargs}
        native = NativeConfig(**native_values)
        super().__init__(
            bos_token_id=native.bos_token_id,
            eos_token_id=native.eos_token_id,
            pad_token_id=native.pad_token_id,
            tie_word_embeddings=False,
            **kwargs,
        )
        for key, value in asdict(native).items():
            setattr(self, key, value)
        self.architectures = ["OuroForCausalLM"]
        self.use_cache = False

    def native_config(self):
        return NativeConfig(**{field.name: getattr(self, field.name) for field in fields(NativeConfig)})

    def to_dict(self):
        result = super().to_dict()
        # Transformers 5 introduces an unused null field. The engine deliberately
        # rejects unknown architectural fields; preserve its native config schema.
        if result.get("rope_parameters") is None:
            result.pop("rope_parameters", None)
        return result


class OuroForCausalLM(ReplayMixin, PreTrainedModel):
    config_class = OuroHFConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OuroReplayDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        native = NativeModel(config.native_config())
        self.model = replay_backbone(native.model)
        self.lm_head = native.lm_head
        self.gradient_checkpointing = False
        self.requires_grad_(True)
        self.model.early_exit_gate.requires_grad_(False)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, torch.nn.Linear | torch.nn.Embedding):
            torch.nn.init.normal_(module.weight, std=self.config.initializer_range)
            if getattr(module, "bias", None) is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, RotaryEmbedding):
            # HF materializes nonpersistent buffers from meta with to_empty.
            # They are absent from safetensors and must be rebuilt, not left
            # uninitialized or restored by a checkpoint weight-key comparison.
            module.inv_freq = module.frequencies(device=module.inv_freq.device)


def register_ouro():
    AutoConfig.register("ouro", OuroHFConfig, exist_ok=True)
    AutoModelForCausalLM.register(OuroHFConfig, OuroForCausalLM, exist_ok=True)


register_ouro()
