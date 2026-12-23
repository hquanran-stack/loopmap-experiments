#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH
python - <<'PY'
import sys,torch,shutil
print(sys.version, torch.__version__, torch.cuda.get_device_name())
assert sys.version_info[:2]==(3,12),'Use Python 3.12 for bundled Linux x86_64 wheels'
assert torch.cuda.is_bf16_supported()
assert shutil.disk_usage('.').free>10*2**30,'Need 10 GiB free for LoRA. For full mode allow 40 GiB.'
PY
sha256sum -c SHA256SUMS --quiet
python -m pip install --no-index --no-deps --upgrade --target .deps wheels/*.whl
PYTHONPATH="$PWD/.deps" python verify.py --gpu
