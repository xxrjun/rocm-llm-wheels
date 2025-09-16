#!/bin/bash

set -euo pipefail

# ===================================================
# Configuration (override via environment variables)
# ===================================================
: "${BASE_DIR:=/mlsteam/data/cache}"                                # <-- MODIFY THIS PATH AS NEEDED
: "${WORKDIR:=$(pwd)/vllm-on-rocm}"
: "${PYTHON_BIN:=python3.12.9}"                                     # Fallback to python3 if 3.12 is unavailable
: "${UV_BIN:=uv}"                                                   # Will be auto-installed if missing
: "${ROCM_VERSION:=6.3}"
: "${PYTORCH_VERSION:=2.8.0}"
: "${TORCH_WHL_INDEX:=https://download.pytorch.org/whl/rocm6.3}"
: "${GPU_ARCHS:=gfx942}"                                            # Default for FlashAttention; adjust to your GPU(s)
: "${PYTORCH_ROCM_ARCH:=gfx90a;gfx942}"
: "${VLLM_REPO_URL:=https://github.com/vllm-project/vllm.git}"      # Or https://github.com/ROCm/vllm
: "${TRITON_REPO_URL:=https://github.com/OpenAI/triton.git}"
: "${TRITON_COMMIT:=e192dba}"
: "${FA_REPO_URL:=https://github.com/ROCm/flash-attention.git}"
: "${FA_COMMIT:=3cea2fb}"
: "${AITER_REPO_URL:=https://github.com/ROCm/aiter.git}"

# ===================================================
# This script installs vLLM with ROCm support.
# Tested on Ubuntu 24.04 with ROCm 6.3.0
# ===================================================
export TORCHINDUCTOR_CACHE_DIR="$BASE_DIR/torchinductor_exec"
export TRITON_CACHE_DIR="$BASE_DIR/triton_exec"
export TRITON_HOME="$BASE_DIR/triton"
export TMPDIR="$BASE_DIR/tmp_exec"

mkdir -p "$BASE_DIR/torchinductor_exec" \
         "$BASE_DIR/triton_exec" \
         "$BASE_DIR/tmp_exec"
chmod 755 "$BASE_DIR/"{torchinductor_exec,triton_exec,tmp_exec}


# ===================================================
# Helpers: logging & checks
# ===================================================
log() { printf "\033[1;34m[INFO]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[WARN]\033[0m %s\n" "$*"; }
err() { printf "\033[1;31m[ERR ]\033[0m %s\n" "$*" >&2; }

have_cmd() { command -v "$1" >/dev/null 2>&1; }
require_cmd() {
  if ! have_cmd "$1"; then
    err "Missing command: $1"
    exit 1
  fi
}

# ===================================================
# System requirements & base tools
# ===================================================
ensure_apt_packages() {
  log "Installing/updating system packages (sudo required)…"
  sudo apt-get update
  sudo apt-get install -y \
    build-essential cmake ninja-build \
    zlib1g-dev libxml2-dev \
    python3-dev pkg-config \
    git curl ca-certificates
}

ensure_uv() {
  if ! have_cmd "$UV_BIN"; then
    log "uv not found; installing uv…"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
    if ! have_cmd uv; then
      err "Automatic uv installation failed. Please install uv and re-run."
      exit 1
    fi
  fi
}

ensure_python() {
  if ! have_cmd "$PYTHON_BIN"; then
    warn "Python binary ${PYTHON_BIN} not found; falling back to system python3."
    PYTHON_BIN=python3
  fi
  require_cmd "$PYTHON_BIN"
  log "Using Python: $("$PYTHON_BIN" -V)"
}

# ===================================================
# ROCm & AMD SMI
# ===================================================
check_rocm() {
  if [ ! -d /opt/rocm ]; then
    warn "/opt/rocm not present. Please install ROCm first."
  fi

  if have_cmd amd-smi; then
    log "amd-smi version: $(amd-smi version || true)"
  else
    warn "amd-smi not found; will install Python amdsmi module."
  fi
}

install_amdsmi_python() {
  log "Installing Python AMD SMI bindings…"
  if [ -d /opt/rocm/share/amd_smi ]; then
    sudo chmod -R 755 /opt/rocm/share/amd_smi/ || true
    uv pip install /opt/rocm/share/amd_smi || uv pip install amdsmi
  else
    uv pip install amdsmi
  fi
}

# ===================================================
# Caches & environment variables
# ===================================================
setup_cache_dirs() {
  log "Creating cache directories under ${BASE_DIR}…"
  mkdir -p \
    "$BASE_DIR/torchinductor_exec" \
    "$BASE_DIR/triton_exec" \
    "$BASE_DIR/triton" \
    "$BASE_DIR/tmp_exec"
  chmod 755 "$BASE_DIR"/{torchinductor_exec,triton_exec,tmp_exec}

  export TORCHINDUCTOR_CACHE_DIR="$BASE_DIR/torchinductor_exec"
  export TRITON_CACHE_DIR="$BASE_DIR/triton_exec"
  export TRITON_HOME="$BASE_DIR/triton"
  export TMPDIR="$BASE_DIR/tmp_exec"

  local BRC="$HOME/.bashrc"
  if ! grep -q "TORCHINDUCTOR_CACHE_DIR" "$BRC" 2>/dev/null; then
    {
      echo ""
      echo "# vLLM/ROCm build caches"
      echo "export TORCHINDUCTOR_CACHE_DIR=\"$TORCHINDUCTOR_CACHE_DIR\""
      echo "export TRITON_CACHE_DIR=\"$TRITON_CACHE_DIR\""
      echo "export TRITON_HOME=\"$TRITON_HOME\""
      echo "export TMPDIR=\"$TMPDIR\""
    } >> "$BRC"
    log "Persisted cache environment variables into $BRC"
  fi
}

# ===================================================
# Virtualenv & PyTorch (ROCm)
# ===================================================
setup_venv() {
  log "Creating uv virtual environment (.venv)…"
  uv venv --python "$PYTHON_BIN" --seed
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -V
  pip -V
}

install_torch() {
  log "Installing PyTorch ${PYTORCH_VERSION} (rocm${ROCM_VERSION})…"
  uv pip uninstall torch || true
  uv pip install --index-url "$TORCH_WHL_INDEX" "torch==${PYTORCH_VERSION}"
}

# ===================================================
# Fetch vLLM source
# ===================================================
clone_vllm() {
  cd "$WORKDIR"
  if [ ! -d vllm ]; then
    log "Cloning vLLM: ${VLLM_REPO_URL}"
    git clone "$VLLM_REPO_URL" vllm
  else
    log "vllm directory already exists; skipping clone."
  fi
  cd vllm
}

# ===================================================
# Build Triton from source
# ===================================================
build_triton() {
  cd "$WORKDIR/vllm"
  if [ ! -d triton ]; then
    log "Cloning Triton: ${TRITON_REPO_URL}"
    git clone "$TRITON_REPO_URL" triton
  else
    log "triton directory already exists."
  fi

  cd triton
  git fetch --all
  git checkout "$TRITON_COMMIT"

  uv pip install ninja cmake==3.26 wheel pybind11
  uv pip uninstall triton || true

  # Hint CMake for zlib/libxml2 if discovery fails in some environments
  export ZLIB_ROOT=/usr
  export LIBXML2_ROOT=/usr
  export ZLIB_LIBRARY=/usr/lib/x86_64-linux-gnu/libz.so
  export ZLIB_INCLUDE_DIR=/usr/include

  # If Triton’s bootstrap downloaded LLVM under ~/.triton, patch LLVMConfig.cmake
  LLVM_CFG=$(find "$HOME/.triton" -type f -path "*/lib/cmake/llvm/LLVMConfig.cmake" 2>/dev/null | head -n1 || true)
  if [ -n "${LLVM_CFG}" ] && [ -f "${LLVM_CFG}" ]; then
    log "Patching LLVMConfig.cmake (zlib paths & AMD backend): ${LLVM_CFG}"
    cp "${LLVM_CFG}" "${LLVM_CFG}.bak" || true
    sed -i \
      -e 's|^set(ZLIB_LIBRARY .*|set(ZLIB_LIBRARY "/usr/lib/x86_64-linux-gnu/libz.so" CACHE FILEPATH "")|g' \
      -e 's|^set(ZLIB_INCLUDE_DIR .*|set(ZLIB_INCLUDE_DIR "/usr/include" CACHE PATH "")|g' \
      -e 's|^set(TRITON_CODEGEN_BACKENDS .*|set(TRITON_CODEGEN_BACKENDS "amd" CACHE PATH "")|g' \
      "${LLVM_CFG}" || true
  else
    warn "LLVMConfig.cmake not found yet; after first build, re-run if zlib detection fails."
  fi

  cd python
  uv pip install .   # This can take a while (LLVM/backends build)
  cd ../..
}

# ===================================================
# Build FlashAttention (ROCm)
# ===================================================
build_flash_attention() {
  cd "$WORKDIR/vllm"
  if [ ! -d flash-attention ]; then
    log "Cloning FlashAttention (ROCm fork): ${FA_REPO_URL}"
    git clone "$FA_REPO_URL" flash-attention
  else
    log "flash-attention directory already exists."
  fi

  cd flash-attention
  git fetch --all
  git checkout "$FA_COMMIT"
  git submodule update --init

  uv pip install packaging
  log "Building with GPU_ARCHS=${GPU_ARCHS} …"
  GPU_ARCHS="${GPU_ARCHS}" python3 setup.py install
  cd ..
}

# ===================================================
# Project dependencies
# ===================================================
install_project_deps() {
  install_amdsmi_python

  uv pip install --upgrade numba scipy huggingface-hub[cli]
  uv pip install "numpy<2"

  cd "$WORKDIR/vllm/requirements"
  uv pip install -r rocm.txt
  uv pip install -U ray==2.49.1
  cd "$WORKDIR/vllm"
}

# ===================================================
# AITER & vLLM (editable installs)
# ===================================================
install_aiter() {
  cd "$WORKDIR/vllm"
  if [ ! -d aiter ]; then
    log "Cloning AITER: ${AITER_REPO_URL}"
    git clone --recursive "$AITER_REPO_URL" aiter
  else
    log "aiter directory already exists."
  fi

  cd aiter
  python3 setup.py develop
}

build_vllm() {
  cd "$WORKDIR/vllm"
  export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH}"
  log "Set PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH}"
  python3 setup.py develop
  uv pip install -e .
}

# ===================================================
# Main
# ===================================================
main() {
  log "==== Starting vLLM on ROCm installation ===="
  log "WORKDIR: $WORKDIR"
  log "BASE_DIR: $BASE_DIR"

  mkdir -p "$WORKDIR"

  ensure_apt_packages
  ensure_uv
  ensure_python
  setup_cache_dirs

  check_rocm

  clone_vllm
  setup_venv
  install_torch

  build_triton
  build_flash_attention

  # source $WORKDIR/vllm/.venv/bin/activate
  install_project_deps
  install_aiter
  build_vllm

  log "==== Installation completed ===="
  log "Activate the environment: source .venv/bin/activate"
  log "Quick ROCm/PyTorch sanity check:"
  cat <<'EOF'
python - <<'PY'
import torch
print("Torch:", torch.__version__,
      "CUDA_available:", torch.cuda.is_available(),
      "HIP:", getattr(torch.version, "hip", None))
PY
EOF
}

main "$@"