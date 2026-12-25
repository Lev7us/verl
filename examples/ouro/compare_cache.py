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
"""Compare the four cache-control reports on matching generated prefixes."""

import json
import sys
from pathlib import Path


def compare(left, right):
    for key in ("prompt_token_ids", "sampling_params", "weight_version"):
        if left[key] != right[key]:
            raise ValueError(f"unmatched {key}")
    errors = []
    for i, (a, b) in enumerate(zip(left["token_ids"], right["token_ids"], strict=False)):
        if a != b:
            break
        if left["exit_depths"][i] != right["exit_depths"][i]:
            raise ValueError("different execution depths")
        errors.append(abs(left["logprobs"][i] - right["logprobs"][i]))
    return {
        "matching_prefix": len(errors),
        "same_tokens": left["token_ids"] == right["token_ids"],
        "max_abs_delta": max(errors, default=None),
    }


def summarize(folder):
    modes = ("off", "on", "chunk-off", "chunk-on")
    reports = {mode: json.loads((folder / f"cache-{mode}.json").read_text()) for mode in modes}
    cases = {f"{prompt}-{t}" for prompt in ("synthetic", "addition", "prose") for t in (0.0, 1.0)}
    if any(set(report) != cases for report in reports.values()):
        raise ValueError("incomplete cache controls")
    results = {}
    for case in sorted(cases):
        off, on, chunk_off, chunk_on = (reports[mode][case] for mode in modes)
        results[case] = {
            "prompt_tokens": len(off[0]["prompt_token_ids"]),
            "generated_tokens": len(off[0]["token_ids"]),
            "cache_hits": {mode: [row["num_cached_tokens"] for row in reports[mode][case]] for mode in modes},
            "off_vs_cold": compare(off[0], on[0]),
            "cold_vs_warm": compare(on[0], on[1]),
            "off_vs_chunk_off": compare(off[0], chunk_off[0]),
            "chunk_off_vs_chunk_cold": compare(chunk_off[0], chunk_on[0]),
            "chunk_cold_vs_chunk_warm": compare(chunk_on[0], chunk_on[1]),
            "repeats": {mode: compare(reports[mode][case][1], reports[mode][case][2]) for mode in modes},
        }
    return results


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
