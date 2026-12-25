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
"""Rebuild the fixed BF16 CUDA IPC schema without pickling Python classes."""

import torch
from vllm_rlt.worker.gpu_worker import LoopWorker


class OuroIPCWorker(LoopWorker):
    def update_weights(self, update_info):
        # torch 2.14 rebuild_cuda_tensor takes 15 arguments. The three Python
        # types are constants for plain BF16 tensors. Only send data via msgpack.
        handles = []
        for row in update_info["ipc_handles"]:
            decoded = {}
            for uuid, args in row.items():
                if len(args) != 12 or args[7] is not False:
                    raise ValueError("invalid detached CUDA IPC tensor descriptor")
                shape, stride, offset, *storage = args
                decoded[uuid] = (
                    torch.Tensor,
                    tuple(shape),
                    tuple(stride),
                    offset,
                    torch.TypedStorage,
                    torch.bfloat16,
                    *storage,
                )
            handles.append(decoded)
        return super().update_weights({**update_info, "ipc_handles": handles})
