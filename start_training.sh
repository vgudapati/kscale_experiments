#!/bin/bash
# Complete training startup script with CUDA environment setup

set -e  # Exit on error

echo "=========================================="
echo "K-Sim Running Policy Training"
echo "=========================================="
echo ""

# Setup CUDA environment
echo "Step 1: Setting up CUDA environment..."
source /home/gvenkat/projects/custom/kscale_experiments/setup_cuda.sh

echo ""
echo "Step 2: Verifying GPU is available..."
GPU_CHECK=$(python -c "import jax; print(jax.default_backend())" 2>&1)
if [[ "$GPU_CHECK" == *"gpu"* ]]; then
    echo "✓ GPU detected and ready"
else
    echo "⚠ Warning: GPU not detected, will use CPU (slower)"
    echo "  To fix: Run 'source setup_cuda.sh' first"
fi

echo ""
echo "Step 3: Starting training..."
echo "=========================================="
echo ""

# Try OSMesa first, fall back to disabling rendering if it fails
export MUJOCO_GL=osmesa

# Start training
cd /home/gvenkat/projects/custom/kscale_experiments
python train_running.py "$@" 2>&1 | tee training_output.log
