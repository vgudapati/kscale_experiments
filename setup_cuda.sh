#!/bin/bash
# Setup script to fix CUDA library paths for JAX

echo "=========================================="
echo "CUDA Environment Setup for K-Sim Training"
echo "=========================================="

# Find conda environment path
CONDA_ENV_PATH="/home/gvenkat/miniconda3/envs/ksim_env"

if [ ! -d "$CONDA_ENV_PATH" ]; then
    echo "Error: ksim_env conda environment not found at $CONDA_ENV_PATH"
    exit 1
fi

echo "Conda environment: $CONDA_ENV_PATH"
echo ""

# Find all NVIDIA CUDA library directories
NVIDIA_LIB_PATH="$CONDA_ENV_PATH/lib/python3.13/site-packages/nvidia"

# Build LD_LIBRARY_PATH with all CUDA libraries
CUDA_LIBS=""
for lib_dir in cusparse cublas cudnn cufft curand cusolver nvjitlink; do
    lib_path="$NVIDIA_LIB_PATH/$lib_dir/lib"
    if [ -d "$lib_path" ]; then
        CUDA_LIBS="$lib_path:$CUDA_LIBS"
        echo "Found: $lib_dir"
    fi
done

# Export the library path
export LD_LIBRARY_PATH="$CUDA_LIBS$LD_LIBRARY_PATH"

echo ""
echo "LD_LIBRARY_PATH updated with CUDA libraries"
echo ""
echo "Testing JAX GPU detection..."
echo "----------------------------------------"

python -c "import jax; print('JAX devices:', jax.devices()); print('Default backend:', jax.default_backend())" 2>&1 | grep -E "devices:|backend:|WARNING"

if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "----------------------------------------"
    echo ""
    echo "✓ Setup complete!"
    echo ""
    echo "To use GPU in your current shell:"
    echo "  source setup_cuda.sh"
    echo ""
    echo "To make this permanent, add to ~/.bashrc:"
    echo "  source $PWD/setup_cuda.sh"
fi
