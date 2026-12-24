#!/usr/bin/env bash
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DEPLOY_DIR/../.." && pwd)"
VENV="${PVSA_ORIN_VENV:-$DEPLOY_DIR/.venv}"
PYTHON="${PYTHON:-python3}"

activate_env() {
  if [[ -f "$VENV/bin/activate" ]]; then
    # shellcheck disable=SC1090
    source "$VENV/bin/activate"
  fi
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.7}"
  export PVSA_TOPP_FLASH_ARCH="${PVSA_TOPP_FLASH_ARCH:-8.7}"
  export PVSA_TOPP_FLASH_STRICT_CUDA=1
  export PVSA_TOPP_ROUTE_CUDA=1
  export MAX_JOBS="${MAX_JOBS:-2}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
}

setup() {
  "$PYTHON" -m venv --system-site-packages "$VENV"
  # shellcheck disable=SC1090
  source "$VENV/bin/activate"
  python -m pip install --upgrade pip
  python -m pip install -r "$DEPLOY_DIR/requirements.txt"
  python - <<'PY'
import torch
import cv2
import matplotlib
if not torch.cuda.is_available():
    raise SystemExit('Jetson-compatible PyTorch with CUDA is required before setup.')
print('torch=', torch.__version__, 'cuda=', torch.version.cuda)
print('device=', torch.cuda.get_device_name(0))
print('opencv=', cv2.__version__, 'matplotlib=', matplotlib.__version__)
PY
  activate_env
  python "$DEPLOY_DIR/build_cuda.py"
}

build() {
  activate_env
  python "$DEPLOY_DIR/build_cuda.py"
}

infer() {
  activate_env
  python "$DEPLOY_DIR/infer_cuda_graph.py" "$@"
}

usage() {
  cat <<'EOF'
Usage:
  bash deploy/orin/orin.sh setup
  bash deploy/orin/orin.sh build
  bash deploy/orin/orin.sh infer --config CONFIG.py --checkpoint MODEL.pth \
      --input IMAGE_OR_DIR --output outputs/orin_masks

Training stays in the original root tools/train.py and is intended for a CUDA server.
EOF
}

command="${1:-}"
if [[ -n "$command" ]]; then shift; fi
case "$command" in
  setup) setup "$@" ;;
  build) build "$@" ;;
  infer) infer "$@" ;;
  *) usage; exit 2 ;;
esac
