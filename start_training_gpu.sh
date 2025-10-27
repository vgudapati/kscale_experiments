#!/bin/bash
# Start training with GPU acceleration

# Set CUDA library paths
export LD_LIBRARY_PATH=/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/cudnn/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/cublas/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/cusparse/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/cusolver/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/cufft/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/curand/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/cuda_runtime/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib:\
/home/gvenkat/miniconda3/envs/ksim_env/lib/python3.13/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH

# No need to set MUJOCO_GL - using mock viewer

# Verify GPU detection
echo "Checking GPU detection..."
python -c "import jax; print('JAX devices:', jax.devices())"

# Start training
echo "Starting training with trajectory saving..."
python train_save_trajectories.py
