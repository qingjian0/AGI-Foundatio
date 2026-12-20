#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA contract requires torch.cuda.is_available()')
print('torch', torch.__version__)
print('cuda', torch.version.cuda)
print('device', torch.cuda.get_device_name(0))
PY

ANC_CUDA_CONTRACT=1 python scripts/anc_tree_vjp.py
ANC_CUDA_CONTRACT=1 python scripts/anc_tree_lm.py
ANC_CUDA_CONTRACT=1 python scripts/anc_memory_probe.py
