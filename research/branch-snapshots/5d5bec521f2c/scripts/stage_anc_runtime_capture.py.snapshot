"""Runtime capture extracted unchanged from main b62a1277ed35bea010550237200c58a854223104."""
import os
from typing import Any

import torch


def checkpoint_runtime_contract(device: torch.device) -> dict[str, Any]:
    """Capture settings that may alter RNG, arithmetic or replay semantics."""
    cuda = device.type == "cuda"
    index = device.index
    if cuda and index is None:
        index = torch.cuda.current_device()
    return {
        "device_type": device.type,
        "device_index": index,
        "torch_version": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_count": torch.cuda.device_count() if cuda else 0,
        "cuda_version": torch.version.cuda if cuda else None,
        "cuda_devices": [
            (torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
            for i in range(torch.cuda.device_count())
        ] if cuda else [],
        "cuda_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if cuda else False,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if cuda else False,
        "cudnn_deterministic": torch.backends.cudnn.deterministic if cuda else False,
        "cudnn_benchmark": torch.backends.cudnn.benchmark if cuda else False,
        "cudnn_version": torch.backends.cudnn.version() if cuda else None,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if cuda else None,
    }
