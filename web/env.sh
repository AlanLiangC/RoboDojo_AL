ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export R="$ROOT/.runtime"
mkdir -p "$R"/{home,tmp,logs,bin}
export HOME="$R/home" XDG_CACHE_HOME="$R/cache" TMPDIR="$R/tmp" HF_HOME="$R/cache/hf"
export UV_CACHE_DIR="$R/cache/uv" UV_PYTHON_INSTALL_DIR="$R/python" UV_SYSTEM_CERTS=true UV_HTTP_TIMEOUT=600
export PIP_CACHE_DIR="$R/cache/pip" PYTHONNOUSERSITE=1 CUDA_HOME=/usr/local/cuda
export PATH="$R/bin:$R/dojo/bin:$CUDA_HOME/bin:$PATH"
export PLAYWRIGHT_BROWSERS_PATH="$R/cache/browsers"
export VK_ICD_FILENAMES="$R/nvidia_icd.json"
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' > "$VK_ICD_FILENAMES"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 TORCH_HOME="$ROOT/checkpoints/torch"
export CUDA_CACHE_PATH="$R/cache/cuda" TORCH_EXTENSIONS_DIR="$R/cache/extensions"
export PYTHONPATH="$ROOT:$ROOT/XPolicyLab"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}" no_proxy="localhost,127.0.0.1,${no_proxy:-}"
ulimit -c 0
