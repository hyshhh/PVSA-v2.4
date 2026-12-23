#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
VENV="${PVSA_VENV:-$ROOT/.venv}"
PYTHON="${PYTHON:-python3}"

activate_env() {
  if [[ -f "$VENV/bin/activate" ]]; then
    # shellcheck disable=SC1090
    source "$VENV/bin/activate"
  fi
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.7}"
  export PVSA_TOPP_FLASH_ARCH="${PVSA_TOPP_FLASH_ARCH:-8.7}"
  export MAX_JOBS="${MAX_JOBS:-2}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
}

setup() {
  "$PYTHON" -m venv --system-site-packages "$VENV"
  # shellcheck disable=SC1090
  source "$VENV/bin/activate"
  python -m pip install --upgrade pip
  python -m pip install -r requirements/orin.txt
  python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('Jetson-compatible PyTorch with CUDA is required before setup.')
print('torch=', torch.__version__, 'cuda=', torch.version.cuda)
print('device=', torch.cuda.get_device_name(0))
PY
  activate_env
  python tools/build_cuda.py
}

build() {
  activate_env
  python tools/build_cuda.py
}

train() {
  activate_env
  python tools/train.py "${PVSA_CONFIG:-configs/pvsa_orin.py}" \
    --work-dir "${PVSA_WORK_DIR:-work_dirs/orin}" "$@"
}

deploy() {
  activate_env
  python tools/infer_cuda_graph.py "$@"
}

usage() {
  cat <<'EOF'
Usage:
  bash orin.sh setup
  bash orin.sh build
  PVSA_DATA_ROOT=/data/gqyyz bash orin.sh train [--amp]
  bash orin.sh deploy --checkpoint work_dirs/orin/epoch_200.pth \
      --input /data/images --output outputs/masks
EOF
}

command="${1:-}"
if [[ -n "$command" ]]; then shift; fi
case "$command" in
  setup) setup "$@" ;;
  build) build "$@" ;;
  train) train "$@" ;;
  deploy) deploy "$@" ;;
  *) usage; exit 2 ;;
esac
