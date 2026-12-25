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
"""Exercise real offline generation, full IPC reload, invalidation and recovery."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from safetensors.torch import load_file

from examples.ouro.plugin import PluginSampling, create_plugin
from examples.ouro.publication import OuroWeightPublisher


def cache_control(engine, mode):
    """Compare only common token prefixes across the four saved reports."""
    tokenizer = engine.llm.get_tokenizer()
    addition = (
        "Solve the following addition problems. Give only the answer.\n"
        + "".join(f"{i} + {i + 1} = {2 * i + 1}\n" for i in range(10, 25))
        + "25 + 26 ="
    )
    prose = (
        "Complete the next sentence.\n"
        + "The rain had stopped, leaving the streets quiet and the windows bright. " * 12
        + "The sun"
    )
    prompts = {"synthetic": [2, 3, 5, 7] * 35, "addition": tokenizer.encode(addition), "prose": tokenizer.encode(prose)}
    results = {}
    for name, prompt in prompts.items():
        for temperature in (0.0, 1.0):
            if mode.endswith("on"):
                assert engine.llm.reset_prefix_cache()
            params = PluginSampling(8 if name == "synthetic" else 16, temperature, 1.0, -1, 0, True, 123)
            rows = [asdict(engine.generate([prompt], [params])[0]) for _ in range(3)]
            assert rows[0]["num_cached_tokens"] == 0
            assert all((r["num_cached_tokens"] > 0) == mode.endswith("on") for r in rows[1:])
            results[f"{name}-{temperature}"] = rows
    return results


def main():
    if not __debug__:
        raise SystemExit("The smoke test requires Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-control", choices=["off", "on", "chunk-off", "chunk-on"])
    args = parser.parse_args()
    mode = args.cache_control or "on"
    engine = create_plugin(
        args.model,
        enable_prefix_caching=mode.endswith("on"),
        long_prefill_token_threshold=128 if mode.startswith("chunk") else 0,
    )
    try:
        weights = load_file(args.model / "model.safetensors", device="cuda:0")
        publisher = OuroWeightPublisher(engine, expected_manifest=engine.manifest)
        prompt = [2, 3, 5, 7] * 35
        params = PluginSampling(8, 0.0, 1.0, -1, 0, True, 123)

        def run(p=params):
            out = engine.generate([prompt], [p])[0]
            assert out.weight_version == publisher.committed_version
            return out

        report = {"torch": torch.__version__, "physical_weights": len(weights)}
        assert publisher.publish(weights.items(), global_step=0) == 1
        if args.cache_control:
            args.output.write_text(json.dumps(cache_control(engine, mode), indent=2) + "\n")
            return
        full = run()
        assert full.exit_depths == [4] * 8
        warm = run()
        print("cache probe", full.num_cached_tokens, warm.num_cached_tokens, full.token_ids, warm.token_ids)
        assert warm.token_ids == full.token_ids and warm.num_cached_tokens > 0
        report["warm"] = asdict(warm)
        shallow = run(replace(params, target_loops=2))
        assert shallow.exit_depths == [4] + [2] * 7
        adaptive = run(replace(params, exit_threshold=0.5))
        forced = run(replace(params, exit_threshold=0.0))
        assert forced.exit_depths == [4] + [1] * 7
        stopped = run(replace(params, stop_token_ids=(full.token_ids[0],)))
        assert stopped.finish_reason == "stop" and stopped.token_ids == full.token_ids[:1]
        report.update(
            {
                k: asdict(v)
                for k, v in {
                    "full": full,
                    "shallow": shallow,
                    "adaptive": adaptive,
                    "forced": forced,
                    "stop": stopped,
                }.items()
            }
        )
        try:
            publisher.publish([next(iter(weights.items()))], global_step=1)
        except ValueError as exc:
            assert "every physical weight" in str(exc)
        else:
            raise AssertionError("partial publication succeeded")
        assert engine.get_weight_version() == 1
        try:
            run()
        except RuntimeError as exc:
            assert "committed publication" in str(exc)
        else:
            raise AssertionError("admitted rollout after partial publication")
        # Change the prompt embeddings to exercise invalidation of cached KV.
        changed = dict(weights)
        changed["model.embed_tokens.weight"] = weights["model.embed_tokens.weight"].roll(1, 0)
        assert publisher.publish(changed.items(), global_step=1) == 3
        modified = run()
        assert modified.num_cached_tokens == 0
        assert modified.logprobs != full.logprobs
        assert publisher.publish(weights.items(), global_step=2) == 4
        restored = run()
        assert restored.num_cached_tokens == 0
        assert restored.token_ids == full.token_ids
        torch.testing.assert_close(torch.tensor(restored.logprobs), torch.tensor(full.logprobs))
        # With the same cold prefix, disabling the metadata must leave the
        # sampled tokens and their raw scores unchanged.
        assert engine.llm.reset_prefix_cache()
        plain = params.native()
        plain.extra_args = {}
        result = engine.llm.generate([{"prompt_token_ids": prompt}], [plain], use_tqdm=False)[0]
        assert not (result.kv_transfer_params or {}).get("rlt_exit_depths")
        row = result.outputs[0]
        assert list(row.token_ids) == restored.token_ids
        assert [choices[t].logprob for t, choices in zip(row.token_ids, row.logprobs, strict=True)] == restored.logprobs
        report.update(
            opt_out_matches=True,
            modified=asdict(modified),
            restored=asdict(restored),
            partial_rejected=True,
            publisher=publisher.state_dict(),
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("PASS", publisher.state_dict(), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
