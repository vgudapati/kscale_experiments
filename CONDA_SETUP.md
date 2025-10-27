# Conda Environment Setup Guide

## Environment Created

A new conda environment named `ksim_env` has been created with all required dependencies for k-sim experiments.

## Environment Details

- **Environment name**: `ksim_env`
- **Python version**: 3.13.9
- **Location**: `/home/gvenkat/miniconda3/envs/ksim_env`

## Installation Steps Completed

### 1. Requirements File Created
Created `requirements.txt` with all necessary dependencies:
- JAX with CUDA 12 support
- MuJoCo and MJX
- K-Sim dependencies (optax, xax, equinox)
- Utilities and visualization tools
- Testing framework (pytest)

### 2. Conda Environment Setup
```bash
conda create -n ksim_env python=3.13 -y
conda run -n ksim_env pip install -r requirements.txt
conda run -n ksim_env pip install -e /home/gvenkat/projects/custom/kscale_experiments/ksim
```

### 3. Packages Installed
All dependencies successfully installed including:
- jax[cuda12] 0.8.0
- mujoco 3.3.7
- mujoco-mjx 3.3.7
- optax 0.2.6
- xax 0.4.4
- equinox 0.13.2
- numpy, scipy, matplotlib
- pytest and other development tools

## Test Results

### Core Functionality Test
```bash
conda run -n ksim_env python test_core_functionality.py
```

**Status**: ✅ PASSED

**Results**:
- ✓ JAX Version: 0.8.0
- ✓ JAX Backend: CPU (note: GPU support requires additional configuration)
- ✓ MuJoCo model loading working
- ✓ MJX (JAX-accelerated MuJoCo) operational
- ✓ Vectorized simulation (64 parallel environments) working
- ✓ JIT compilation performance: 59,543 steps/sec (119x real-time)

### K-Sim Package Tests
```bash
conda run -n ksim_env pytest ksim/tests/ -v
```

**Status**: ✅ PASSED

**Results**:
- 27 tests passed
- 1 test skipped
- 1 warning (non-critical)
- All core k-sim functionality validated

**Test Coverage**:
- ✓ Commands module
- ✓ Randomizations
- ✓ Resets
- ✓ Rewards (9 tests)
- ✓ Terminations

## Using the Environment

### Activate the environment
```bash
conda activate ksim_env
```

### Deactivate the environment
```bash
conda deactivate
```

### Run Python scripts
```bash
conda run -n ksim_env python your_script.py
```

### Run tests
```bash
conda run -n ksim_env pytest ksim/tests/
```

### Run the validation script
```bash
conda run -n ksim_env python test_core_functionality.py
```

## GPU Support Note

The current conda environment is running on CPU. While the CPU performance is excellent (59,543 steps/sec), if you need GPU acceleration:

1. Ensure CUDA libraries are properly installed on the system
2. You may need to set environment variables to point to system CUDA:
   ```bash
   export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
   ```
3. Or install CUDA toolkit via conda:
   ```bash
   conda install -c nvidia cuda-toolkit
   ```

However, the CPU performance is already very good for development and testing.

## Files Created

1. `requirements.txt` - Complete list of project dependencies
2. `CONDA_SETUP.md` - This setup guide (current file)

## Next Steps

1. **Start Training**: You can now start developing and training policies
   ```bash
   conda activate ksim_env
   python your_training_script.py
   ```

2. **Run Examples**: Try the k-sim examples (note: some may have API compatibility issues as documented in README.md)

3. **Develop Custom Scripts**: Build your own training scripts using the validated k-sim stack

## Troubleshooting

### Environment doesn't activate
Make sure conda is properly initialized:
```bash
conda init bash
source ~/.bashrc
```

### Import errors
Verify k-sim is installed in development mode:
```bash
conda run -n ksim_env pip show ksim
```

### Test failures
Re-run the validation script to check the environment:
```bash
conda run -n ksim_env python test_core_functionality.py
```

## Environment Management

### List all conda environments
```bash
conda env list
```

### Remove the environment (if needed)
```bash
conda env remove -n ksim_env
```

### Recreate from requirements
```bash
conda create -n ksim_env python=3.13 -y
conda run -n ksim_env pip install -r requirements.txt
conda run -n ksim_env pip install -e ksim
```

---

**Environment Status**: ✅ Ready for use
**Last Updated**: October 26, 2025
