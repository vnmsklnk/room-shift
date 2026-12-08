# Run from the project root.
mkdir -p work/tmp work/cache
export TMPDIR="$PWD/work/tmp" XDG_CACHE_HOME="$PWD/work/cache"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export TRITON_CACHE_DIR="$PWD/work/cache/triton" TORCH_HOME="$PWD/work/cache/torch"
export MPLCONFIGDIR="$PWD/work/cache/matplotlib" HF_HOME="$PWD/work/models/huggingface"
export TORCHINDUCTOR_CACHE_DIR="$PWD/work/cache/inductor"
export WARPCONVNET_BENCHMARK_CACHE_DIR="$PWD/work/cache/warpconvnet"
export CUDA_CACHE_PATH="$PWD/work/cache/cuda"
