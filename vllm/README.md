# vLLM on ROCm

Make sure you modify the config section as needed.

```shell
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

```

Change to executable and run:

```bash
chmod +x install_vllm_on_rocm.sh
./install_vllm_on_rocm.sh
```

After installation, you should see a directory structure like this:

```bash
# ~/vllm-on-rocm/
$ tree -L 2
.
`-- vllm
    |-- CMakeLists.txt
    |-- CODE_OF_CONDUCT.md
    |-- CONTRIBUTING.md
    |-- DCO
    |-- LICENSE
    |-- MANIFEST.in
    |-- README.md
    |-- RELEASE.md
    |-- SECURITY.md
    |-- benchmarks
    |-- cmake
    |-- csrc
    |-- docker
    |-- docs
    |-- examples
    |-- find_cuda_init.py
    |-- flash-attention
    |-- format.sh
    |-- mkdocs.yaml
    |-- pyproject.toml
    |-- requirements
    |-- setup.py
    |-- tests
    |-- tools
    |-- triton
    |-- use_existing_torch.py
    `-- vllm

13 directories, 15 files
```
