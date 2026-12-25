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
"""Fail-closed adapter checks independent of the GPU worker."""

from types import SimpleNamespace as NS

import pytest
import torch

from examples.ouro.plugin import PluginBackend, PluginSampling, decode_output
from examples.ouro.publication import OuroWeightPublisher


def output():
    row = NS(
        token_ids=[7, 8],
        finish_reason="stop",
        weight_versions=[NS(start=0, end=2, version="3")],
        logprobs=[{1: NS(logprob=-0.1), 7: NS(logprob=-1.5)}, {8: NS(logprob=-0.2)}],
    )
    return NS(
        finished=True,
        prompt_token_ids=[2],
        request_id="a",
        kv_transfer_params={"rlt_exit_depths": [4, 2]},
        outputs=[row],
    )


def decode(result):
    return decode_output(result, [2], PluginSampling(2, 1.0, 1.0, -1, 0, False, 11), 3, 4)


def test_decode_uses_selected_token_and_committed_depth():
    result = decode(output())
    assert result.logprobs == [-1.5, -0.2]
    assert result.exit_depths == [4, 2]
    assert result.weight_version == 3 and result.sampling_params.seed == 11


@pytest.mark.parametrize("depths", [None, [], [4], [4, 0], [2, 2], [4, True], [4, 5]])
def test_invalid_exit_trace(depths):
    result = output()
    result.kv_transfer_params["rlt_exit_depths"] = depths
    with pytest.raises(ValueError, match="depths"):
        decode(result)


@pytest.mark.parametrize(
    "change",
    [
        {"weight_versions": []},
        {"weight_versions": [NS(start=0, end=1, version="3")]},
        {"weight_versions": [NS(start=0, end=2, version="2")]},
        {"weight_versions": [NS(start=0, end=1, version="2"), NS(start=1, end=2, version="3")]},
        {"finish_reason": "abort"},
        {"logprobs": None},
        {"logprobs": [{}, {}]},
        {"logprobs": [{7: NS(logprob=float("nan"))}, {8: NS(logprob=0.0)}]},
    ],
)
def test_unusable_completion(change):
    result = output()
    vars(result.outputs[0]).update(change)
    with pytest.raises(ValueError):
        decode(result)


def test_failed_transfer_cannot_admit_or_retry_on_damaged_worker(monkeypatch):
    llm = NS(get_weight_version=lambda: "default")
    engine = PluginBackend(llm, {"a": (2,), "b": (2,)}, 4)
    publisher = OuroWeightPublisher(engine)
    tensors = [("a", torch.ones(2)), ("b", torch.ones(2))]
    with pytest.raises(RuntimeError, match="complete physical"):
        publisher.publish(tensors[:1], global_step=0)
    with pytest.raises(RuntimeError, match="committed"):
        engine.generate([], [])

    def fail():
        raise RuntimeError("worker error")

    monkeypatch.setattr(engine, "_transfer", fail)
    with pytest.raises(RuntimeError, match="worker error"):
        publisher.publish(tensors, global_step=0)
    assert publisher.committed_version == 0 and publisher.last_attempted_version == 2
    with pytest.raises(RuntimeError, match="committed"):
        engine.generate([], [])
    with pytest.raises(RuntimeError, match="replace"):
        publisher.publish(tensors, global_step=0)


def test_replay_gradients_and_packed_boundaries():
    from examples.ouro.plugin_hf import OuroConfig, OuroForCausalLM

    config = OuroConfig(
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        num_key_value_heads=2,
        num_hidden_layers=2,
        total_ut_steps=4,
        intermediate_size=48,
        vocab_size=37,
    )
    model = OuroForCausalLM(config)
    ids = torch.tensor([[2, 3, 5, 7, 11]])
    depths = torch.tensor([[4, 1, 4, 4, 1]])
    packed = model(input_ids=ids, execution_depths=depths, cu_seqlens=torch.tensor([0, 3, 5])).logits
    separate = model(input_ids=ids[:, :3], execution_depths=depths[:, :3]).logits
    torch.testing.assert_close(packed[:, :3], separate)
    packed.square().mean().backward()
    grad = model.model.layers[0].self_attn.k_proj.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    assert model.model.early_exit_gate.weight.grad is None


def test_adapter_shifts_depths_and_pads_missing_pad_id(tmp_path):
    from examples.ouro.plugin_hf import OuroConfig
    from examples.ouro.rollout import OuroRollout
    from verl import DataProto
    from verl.workers.config import HFModelConfig, RolloutConfig

    config = OuroConfig(
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        num_hidden_layers=2,
        intermediate_size=48,
        vocab_size=37,
        architectures=["OuroForCausalLM"],
    )
    config.save_pretrained(tmp_path)
    model = HFModelConfig(
        path=str(tmp_path),
        load_tokenizer=False,
        external_lib="examples.ouro.plugin_hf",
        override_config={"attn_implementation": "eager"},
    )
    rc = RolloutConfig(
        name="vllm_rlt",
        mode="async",
        tensor_model_parallel_size=1,
        response_length=4,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        engine_kwargs={"vllm_rlt": {"contract": "plugin"}},
    )
    llm = NS(get_weight_version=lambda: "3", generate=lambda *a, **kw: [output()])
    rollout = OuroRollout(
        rc, model, None, backend=PluginBackend(llm, {}, 4), device="cpu", backend_logprobs_mode="raw_logprobs"
    )
    data = rollout.generate_sequences(
        DataProto.from_dict(tensors={"input_ids": torch.tensor([[0, 2]]), "attention_mask": torch.tensor([[0, 1]])})
    )
    assert data.batch["execution_depths"].tolist() == [[1, 4, 2, 1, 1, 1]]
    assert data.batch["responses"].tolist() == [[7, 8, 0, 0]]
    assert data.batch["response_mask"].tolist() == [[True, True, False, False]]
    assert data.batch["weight_version"].tolist() == [3]


def test_hf_roundtrip_keeps_gate_frozen(tmp_path):
    from examples.ouro.plugin_hf import OuroConfig, OuroForCausalLM

    config = OuroConfig(
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=48,
        vocab_size=37,
    )
    model = OuroForCausalLM(config)
    model.save_pretrained(tmp_path)
    restored = OuroForCausalLM.from_pretrained(tmp_path)
    assert not restored.model.early_exit_gate.weight.requires_grad
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(model(input_ids=ids).logits, restored(input_ids=ids).logits)
