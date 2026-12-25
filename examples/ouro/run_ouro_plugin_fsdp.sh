#!/usr/bin/env bash
# Run in a dedicated Linux environment with the Phase 0 RLT patch installed.
set -euo pipefail
model=$(realpath "${1:?provide local Ouro-1.4B path}")
mkdir -p "${2:?provide an output directory}"
out=$(realpath "$2")
cd "$(dirname "$0")/../.."
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_PLUGINS=rlt HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_RUST_FRONTEND=0
export OMP_NUM_THREADS=2
unset VLLM_ALLOW_INSECURE_SERIALIZATION
echo "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af  $model/model.safetensors" | sha256sum -c -
python - <<'PY'
from importlib.metadata import version
import torch

assert version("vllm") == "0.35.0rc0"
assert torch.__version__.split("+")[0] == "2.14.0"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory)
PY
python -m examples.ouro.validate_plugin --model "$model" --output "$out/plugin.json" 2>&1 | tee "$out/plugin.log"
for mode in full adaptive; do
    steps=1
    threshold=1.0
    if [[ "$mode" == adaptive ]]; then
        threshold=0.5
        steps=2
    fi
    python -m torch.distributed.run --standalone --nproc-per-node=1 -m examples.ouro.train \
        --engine-contract plugin --model "$model" --output "$out/$mode.json" \
        --steps "$steps" --response-length 16 --exit-threshold "$threshold" 2>&1 | tee "$out/$mode.log"
done
