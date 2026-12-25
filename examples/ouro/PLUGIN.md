# Ouro on the RLT plugin

The opt-in `--engine-contract plugin` profile connects the existing synchronous
GRPO recipe to the vLLM offline API. It targets a single colocated GPU. The
October profiles still use their own engine revisions.

## Contract

- [RLT dd93dd8](https://github.com/Lev7us/vllm-rlt/commit/dd93dd84ebbf6e308cfe12563ae58503a33bcf83)
  adds the [opt-in depth trace](https://github.com/InferMatrixLab/vllm-rlt/pull/306)
  on top of `22e334e`. For each request the adapter requires one completion,
  one raw logprob per selected ID, one committed depth per token and one
  matching weight-version span covering every output token. The depth bridge
  uses `RequestOutput.kv_transfer_params["rlt_exit_depths"]`. It does not need
  a KV connector. Unpatched RLT cannot satisfy this contract.
- [Rollout](rollout.py) shifts the trace for replay. The first score is
  produced by full-depth prefill. Depths for subsequent scores belong to the
  preceding input tokens. [The HF model](plugin_hf.py) uses the original
  unfused tensors and freezes the exit gate. [Replay](hf_replay.py) shares
  the recurrent core and reuses the last executed KV at skipped depths.
- [Publication](plugin.py) validates the complete single-file checkpoint,
  stages 269 physical BF16 tensors and resets prefix caching before a native
  vLLM IPC transaction. The publisher bucket size does not cap the total
  staging allocation. The [worker](plugin_worker.py) rebuilds the pinned
  torch 2.14 CUDA descriptors from data-only messages. A failed preflight
  blocks admission until a full retry. A failed worker transaction requires
  replacing that engine.

## Reproduction

Use Python 3.12 on Linux, torch 2.14.0+cu130, Triton 3.8.0,
[the vLLM 0.35.0rc0 wheel](https://wheels.vllm.ai/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm-0.35.0rc0-cp38-abi3-manylinux_2_28_x86_64.whl),
Transformers 5.24.1 and TensorDict 0.10.0. Install the RLT commit above in
the same environment as this verl checkout. Use the local weights and
tokenizer from [Ouro-1.4B revision 574fa66](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1).
The script checks the weight file hash. Run from the verl root with
`OURO_MODEL` set to the checkpoint directory.

```bash
CUDA_VISIBLE_DEVICES="" VLLM_PLUGINS="" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  python -m pytest -q examples/ouro/tests/test_{plugin,recipe,backend}.py \
  -k 'not current_cpu_engine_outputs and not current_engine_cannot_claim and not trace_ids_reuse_semantic_trace'
export CUDA_VISIBLE_DEVICES=0
bash examples/ouro/run_ouro_plugin_fsdp.sh "$OURO_MODEL" results
```

The CPU selection passed 59 tests and excluded three legacy engine cases.
The separate historical suites passed 110 tests with 22 skips on #78 and
96 with 36 skips on #83.

## Single-GPU results

Tested [3cc2873](https://github.com/Lev7us/verl/commit/3cc2873be87ae5ef324ee7b828867eafd9b813fb)
on one RTX 4090 reporting 49,140 MiB, BF16, eager Triton attention,
asynchronous RLT scheduling and synchronous optimizer steps.
[The IPC probe](results/2026-12-25/plugin.json) rejected a partial v2
publication and blocked generation. Changing the embedding in v3 and
restoring the original weights in v4 both produced zero cache hits.
The restored cold IDs and raw scores exactly matched v1. Disabling the
depth trace also preserved the cold greedy output and scores.

Each step uses four arithmetic prompts with two samples per prompt and a
16-token limit. Each run starts at v1. The reported score error compares
the training replay to the selected raw rollout logprobs. The existing
smoke limits are 0.5 for the maximum absolute logprob error and [0.5, 2]
for the behavior ratio.

| Run | Versions | Tokens | Gradient norm | Max absolute error | Ratio range |
| --- | --- | ---: | ---: | ---: | ---: |
| [full 1](results/2026-12-25/full.json) | 1 → 2 | 109 | 8.8016 | 0.127157 | 0.8806–1.1101 |
| [adaptive 1](results/2026-12-25/adaptive.json) | 1 → 2 | 109 | 8.5814 | 0.104648 | 0.9046–1.1103 |
| [adaptive 2](results/2026-12-25/adaptive.json) | 2 → 3 | 128 | 8.6365 | 0.162602 | 0.8499–1.1137 |

Single-rank FSDP uses `NO_SHARD`. These runs check gradients and repeated
publication. They do not establish exact replay, convergence, distributed
sharding, checkpoint recovery on the plugin, or a throughput improvement.
The legacy Ray, speculative, P/D, graph and N+2 results do not carry over.
An earlier worker variant produced a different sampled suffix on one of
eight fixed-depth completions at the same seed. The cause is unresolved.

## Prefix-cache controls

For each engine setting the [probe](validate_plugin.py) publishes identical
weights and runs each prompt three times. Enabled caches are reset at the
start of each group. Compare selected scores only over common token prefixes.

```bash
export CUDA_VISIBLE_DEVICES=0 VLLM_PLUGINS=rlt VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_RUST_FRONTEND=0 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
unset VLLM_ALLOW_INSECURE_SERIALIZATION
mkdir -p results
for mode in off on chunk-off chunk-on; do
  python -m examples.ouro.validate_plugin --model "$OURO_MODEL" \
    --cache-control "$mode" --output "results/cache-$mode.json"
done
python examples/ouro/compare_cache.py results > results/cache.json
```

[Six paired cases](results/2026-12-25/cache.json) cover a synthetic
prompt, arithmetic and prose with greedy decoding and temperature 1
sampling (seed 123). All 80 generated IDs matched between cold and warm
requests. The default synthetic greedy case differed by up to 0.043038
in selected logprobs and the largest difference overall was 0.120644.
With caching disabled, changing the prefill split alone produced a
maximum difference of 0.194263. With `long_prefill_token_threshold=128`
matching the 128-token reused prefix, cold and warm scores agreed exactly
in all six cases. That control changes the baseline scores too. It supports
sensitivity to prefill partitioning without identifying a specific kernel.
The recipe leaves the default threshold unchanged.
