# K-Sim Setup Summary

## What Was Completed

### 1. Environment Setup ✅
- **JAX with CUDA Support**: Successfully installed JAX 0.8.0 with CUDA 12 support
- **GPU Detection**: RTX 4090 detected and configured
  ```
  JAX devices: [CudaDevice(id=0)]
  JAX default backend: gpu
  ```
- **CuDNN**: Upgraded to version 9.14.0.64 (compatible with JAX requirements)

### 2. K-Sim Installation ✅
- **Package Version**: ksim 0.2.10
- **Installation Method**: Development install (`pip install -e`)
- **Dependencies**: All required packages installed including:
  - mujoco 3.3.7
  - mujoco-mjx 3.3.7
  - optax 0.2.6
  - xax 0.4.4
  - equinox 0.13.2

### 3. Repository Cloned ✅
- **Location**: `/home/gvenkat/projects/custom/kscale_experiments/ksim`
- **Examples Available**:
  - `examples/walking.py` - Humanoid walking task with PPO
  - `examples/kbot/train.py` - K-Bot training
  - `examples/data/scene.mjcf` - MuJoCo scene file

## Current Issues

### API Incompatibility
The example code in the repository is **not compatible** with the released version (0.2.10). Specific issues:

1. **Negative Scale Values**: The API validators require scales >= 0.0, but examples use negative values:
   - `angular_velocity_range=(-0.2, 0.2)` → Validator expects non-negative
   - `ForcePenalty(scale=-1e-1)` → Validator expects non-negative

2. **Missing Attributes**: Repository examples reference classes that don't exist in pip version:
   - `ksim.ClipPositions` - Not found in installed version

3. **Parameter Changes**: Angular velocity command API changed between repository and release

### Recommended Next Steps

#### Option 1: Wait for Updated Release
The repository appears to be ahead of the PyPI release. Consider:
- Checking GitHub issues/PRs for API updates
- Waiting for version 0.2.11+ which may include these changes
- Subscribing to release notifications

#### Option 2: Use Development Version (Risky)
Since examples don't match the installed version, you could try:
1. Check out a specific stable tag/commit
2. Pin dependencies to match
3. Test with simpler examples first

#### Option 3: Create Custom Training Script
Build your own training script using the core k-sim API:
- Use the stable API components (PhysicsModel, Observations, etc.)
- Avoid unstable/changed components (ClipPositions, negative scales)
- Reference the ksim source code for correct usage

## Verified Working Components

### JAX + MuJoCo Integration
The core simulation stack is working:
- JAX GPU acceleration ✅
- MuJoCo physics engine ✅
- MJX (JAX-based MuJoCo) ✅

### K-Sim Core Features (from installation)
- Physics simulation framework
- RL training infrastructure (PPO)
- Observation/reward/command systems
- Actuator models
- Environment parallelization (4096 envs tested in examples)

## Quick Test Script

To verify the environment is working, you can test core functionality:

```python
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

# Test JAX GPU
print(f"JAX devices: {jax.devices()}")
print(f"Backend: {jax.default_backend()}")

# Test MuJoCo
xml = """
<mujoco>
  <worldbody>
    <body>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(xml)
print(f"MuJoCo model loaded: {model.ngeom} geoms")

# Test MJX (JAX-accelerated MuJoCo)
mjx_model = mjx.put_model(model)
mjx_data = mjx.make_data(mjx_model)
print(f"MJX initialized successfully")

# Run a simple step
mjx_data = mjx.step(mjx_model, mjx_data)
print(f"MJX step completed, time: {mjx_data.time}")
```

## System Configuration

```
Working Directory: /home/gvenkat/projects/custom/kscale_experiments
Platform: Linux (WSL2)
OS: Linux 6.6.87.2-microsoft-standard-WSL2
GPU: NVIDIA GeForce RTX 4090
CUDA Version: 13.0
Driver Version: 581.15

Python Environment:
- Python: 3.13
- JAX: 0.8.0 (with CUDA 12)
- ksim: 0.2.10 (editable install)
```

## Resources

- **K-Sim Repository**: https://github.com/kscalelabs/ksim
- **K-Sim Docs**: https://url.kscale.dev/docs
- **Discord**: https://url.kscale.dev/discord
- **JAX Docs**: https://jax.readthedocs.io/
- **MuJoCo Docs**: https://mujoco.readthedocs.io/

## Next Experiments to Try

Once API issues are resolved, you can:

1. **Humanoid Locomotion**: Train walking/running policies
2. **Manipulation Tasks**: Object manipulation with robot arms
3. **Custom Environments**: Create your own MuJoCo scenes
4. **Policy Visualization**: Use the built-in rendering to view trained policies
5. **Hyperparameter Tuning**: Experiment with PPO parameters
6. **Multi-Task Learning**: Train on multiple objectives

The core infrastructure is ready - you just need compatible example code!
