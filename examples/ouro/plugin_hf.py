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
"""Train on the original unfused checkpoint, independent of vLLM worker state."""

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel
from vllm_rlt.models.ouro_config import OuroConfig

from examples.ouro.hf_replay import ReplayMixin
from examples.ouro.model import OuroReplayDecoderLayer


class TrainingRoPE(nn.Module):
    """Recompute the small FP32 frequency vector even after meta initialization."""

    def __init__(self, config):
        super().__init__()
        self.dim = config.head_dim
        self.theta = config.rope_theta

    def forward(self, hidden, positions):
        indices = torch.arange(0, self.dim, 2, dtype=torch.float32, device=positions.device)
        phase = positions.float()[:, None] * (1.0 / (self.theta ** (indices / self.dim)))
        phase = torch.cat((phase, phase), dim=-1)
        return phase.cos().to(hidden.dtype), phase.sin().to(hidden.dtype)


class TrainingMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        h, mid = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(h, mid, bias=False)
        self.up_proj = nn.Linear(h, mid, bias=False)
        self.down_proj = nn.Linear(mid, h, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def make_layer(config):
    h = config.hidden_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    layer = nn.Module()
    attn = layer.self_attn = nn.Module()
    attn.config = config
    attn.q_proj = nn.Linear(h, q, bias=False)
    attn.k_proj = nn.Linear(h, kv, bias=False)
    attn.v_proj = nn.Linear(h, kv, bias=False)
    attn.o_proj = nn.Linear(q, h, bias=False)
    layer.mlp = TrainingMLP(config)
    for name in ("input_layernorm", "input_layernorm_2", "post_attention_layernorm", "post_attention_layernorm_2"):
        layer.add_module(name, nn.RMSNorm(h, eps=config.rms_norm_eps))
    return OuroReplayDecoderLayer(layer)


class OuroForCausalLM(ReplayMixin, PreTrainedModel):
    config_class = OuroConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OuroReplayDecoderLayer"]

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # HF can replace parameters when materializing a meta model.
        result = super().from_pretrained(*args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        model.model.early_exit_gate.requires_grad_(False)
        return result

    def __init__(self, config):
        super().__init__(config)
        if config.hidden_act != "silu" or config.tie_word_embeddings or config.use_sliding_window:
            raise ValueError("expected untied, dense SiLU Ouro")
        if config.rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("training replay requires unscaled rotary embeddings")
        if getattr(config, "head_dim", None) is None:
            config.head_dim = config.hidden_size // config.num_attention_heads
        h = config.hidden_size
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, h)
        self.model.layers = nn.ModuleList(make_layer(config) for _ in range(config.num_hidden_layers))
        self.model.rotary_emb = TrainingRoPE(config)
        self.model.norm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.model.early_exit_gate = nn.Linear(h, 1)
        self.lm_head = nn.Linear(h, config.vocab_size, bias=False)
        self.gradient_checkpointing = False
        self.post_init()
        self.model.early_exit_gate.requires_grad_(False)


AutoConfig.register("ouro", OuroConfig, exist_ok=True)
AutoModelForCausalLM.register(OuroConfig, OuroForCausalLM, exist_ok=True)
