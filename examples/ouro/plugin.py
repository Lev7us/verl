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
"""Synchronous Ouro bridge for the vLLM 0.35.0rc0 RLT plugin.

The trainer owns one exclusive offline engine. Validate the full checkpoint
before opening an IPC transaction. A worker-side failure fences that engine
until it is replaced. Never publish a version on an incomplete transfer.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open


@dataclass(frozen=True)
class PluginSampling:
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    logprobs: int
    ignore_eos: bool
    seed: int
    exit_threshold: float | None = None
    target_loops: int | None = None
    stop_token_ids: tuple[int, ...] = ()

    def native(self):
        from vllm import SamplingParams

        if self.logprobs != 0 or type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Ouro needs selected logprobs and an explicit seed")
        extra = {"rlt_return_exit_depths": True}
        if self.exit_threshold is not None:
            extra["rlt_exit_threshold"] = self.exit_threshold
        if self.target_loops is not None:
            extra["rlt_target_loops"] = self.target_loops
        return SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            logprobs=0,
            ignore_eos=self.ignore_eos,
            seed=self.seed,
            stop_token_ids=list(self.stop_token_ids),
            extra_args=extra,
            detokenize=False,
        )


@dataclass
class PluginOutput:
    request_id: str
    prompt_token_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]
    exit_depths: list[int]
    sampling_params: PluginSampling
    finish_reason: str
    weight_version: int
    num_cached_tokens: int | None = None
    finished: bool = True


def decode_output(result, prompt, params, version, max_loops):
    if not result.finished or result.prompt_token_ids != prompt or len(result.outputs) != 1:
        raise ValueError("expected exactly one finished completion for the supplied prompt")
    row = result.outputs[0]
    ids = list(row.token_ids)
    n = len(ids)
    if row.finish_reason not in ("length", "stop") or not 0 < n <= params.max_tokens:
        raise ValueError("invalid completion length or finish reason")
    spans = row.weight_versions or []
    if len(spans) != 1 or (spans[0].version, spans[0].start, spans[0].end) != (str(version), 0, n):
        raise ValueError("missing, mixed or stale weight version spans")
    depths = (result.kv_transfer_params or {}).get("rlt_exit_depths")
    if (
        not isinstance(depths, list)
        or len(depths) != n
        or depths[0] != max_loops
        or any(type(d) is not int or not 1 <= d <= max_loops for d in depths)
    ):
        raise ValueError("missing or invalid RLT commit depths; install the Phase 0 RLT patch")
    if row.logprobs is None or len(row.logprobs) != n:
        raise ValueError("missing selected-token logprobs")
    scores = []
    for token, choices in zip(ids, row.logprobs, strict=True):
        if not choices or token not in choices:
            raise ValueError("missing sampled token in logprobs")
        score = float(choices[token].logprob)
        if not math.isfinite(score) or score > 0:
            raise ValueError("invalid raw logprob")
        scores.append(score)
    return PluginOutput(
        result.request_id,
        prompt,
        ids,
        scores,
        depths,
        params,
        row.finish_reason,
        version,
        getattr(result, "num_cached_tokens", None),
    )


def checkpoint_manifest(model):
    with safe_open(str(Path(model) / "model.safetensors"), framework="pt", device="cpu") as weights:
        return {name: tuple(weights.get_slice(name).get_shape()) for name in weights.keys()}


def create_plugin(
    model,
    *,
    max_num_seqs=2,
    max_model_len=512,
    async_scheduling=True,
    enable_prefix_caching=True,
    long_prefill_token_threshold=0,
):
    from vllm import LLM

    scheduler = "async_scheduler.LoopAsyncScheduler" if async_scheduling else "scheduler.LoopScheduler"
    manifest = checkpoint_manifest(model)
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        enforce_eager=True,
        generation_config="vllm",
        scheduler_cls="vllm_rlt.core." + scheduler,
        worker_cls="examples.ouro.plugin_worker.OuroIPCWorker",
        async_scheduling=async_scheduling,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        enable_prefix_caching=enable_prefix_caching,
        long_prefill_token_threshold=long_prefill_token_threshold,
        kv_cache_memory_bytes=1 << 30,
        gpu_memory_utilization=0.22,
        attention_backend="TRITON_ATTN",
        logprobs_mode="raw_logprobs",
        weight_transfer_config={"backend": "ipc"},
    )
    llm.init_weight_transfer_engine({"init_info": {"packed": False}})
    return PluginBackend(llm, manifest, llm.model_config.hf_config.total_ut_steps)


class PluginBackend:
    """Serialize generation and full BF16 publication on a colocated CUDA device."""

    def __init__(self, llm, manifest, max_loops):
        self.llm = llm
        self.manifest = manifest
        self.max_loops = max_loops
        self.pending = None
        self.staged = {}
        self.failed = False
        self.closed = False

    def get_weight_version(self):
        label = self.llm.get_weight_version()
        if label == "default":
            return 0  # initial weights are not admitted for training
        if not isinstance(label, str) or not label.isdecimal() or str(int(label)) != label or int(label) < 1:
            raise ValueError("unexpected vLLM weight version")
        return int(label)

    def start_weight_update(self, *, version):
        if self.closed or self.failed:
            raise RuntimeError("replace the closed or failed engine")
        if type(version) is not int or version <= max(self.get_weight_version(), self.pending or 0):
            raise ValueError("publication requires a fresh version")
        self.pending = version
        self.staged.clear()

    def update_weights(self, bucket):
        if self.pending is None or self.failed or self.closed:
            raise RuntimeError("no active publication")
        for name, tensor in bucket:
            if name in self.staged or self.manifest.get(name) != tuple(tensor.shape) or tensor.dtype != torch.bfloat16:
                raise ValueError(f"invalid physical BF16 weight: {name}")
            self.staged[name] = tensor.detach().contiguous()

    def finish_weight_update(self):
        if self.closed or self.failed or self.pending is None or self.staged.keys() != self.manifest.keys():
            raise RuntimeError("complete physical checkpoint required")
        self.failed = True
        try:
            self._transfer()
            if self.get_weight_version() != self.pending:
                raise RuntimeError("vLLM did not confirm the new weight version")
            self.pending = None
            self.failed = False
        finally:
            self.staged.clear()

    def _transfer(self):
        from torch.multiprocessing.reductions import reduce_tensor

        # Match vLLM's unpacked IPC protocol. Hold contiguous tensors through
        # finish so the worker can materialize fused projections across layers.
        device = torch.cuda.current_device()
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        handles = []
        for tensor in self.staged.values():
            if not tensor.is_cuda or tensor.device.index != device:
                raise ValueError("IPC export must be on the colocated training GPU")
            _, args = reduce_tensor(tensor)
            if len(args) != 15 or (args[0], args[4], args[5]) != (torch.Tensor, torch.TypedStorage, torch.bfloat16):
                raise RuntimeError("expected the torch 2.14 BF16 CUDA IPC schema")
            handles.append({uuid: (list(args[1]), list(args[2]), args[3], *args[6:])})
        torch.cuda.synchronize(device)
        if not self.llm.reset_prefix_cache():
            raise RuntimeError("prefix cache reset rejected")
        self.llm.start_weight_update()
        self.llm.update_weights(
            {
                "update_info": {
                    "names": list(self.staged),
                    "dtype_names": ["bfloat16"] * len(handles),
                    "shapes": [list(t.shape) for t in self.staged.values()],
                    "ipc_handles": handles,
                }
            }
        )
        self.llm.finish_weight_update(weight_version=str(self.pending))

    def generate(self, prompts, params):
        if self.closed or self.failed or self.pending is not None or not (version := self.get_weight_version()):
            raise RuntimeError("a complete committed publication is required")
        samples = params if isinstance(params, list) else [params] * len(prompts)
        results = self.llm.generate(
            [{"prompt_token_ids": row} for row in prompts], [s.native() for s in samples], use_tqdm=False
        )
        return [
            decode_output(out, prompt, sample, version, self.max_loops)
            for out, prompt, sample in zip(results, prompts, samples, strict=True)
        ]

    def close(self):
        if not self.closed:
            self.closed = True
            self.staged.clear()
            try:
                # An in-flight failed IPC transaction cannot be shut down
                # individually. Discard the entire engine on that path.
                if not self.failed:
                    self.llm.shutdown_weight_transfer_engine()
            finally:
                self.llm = None
