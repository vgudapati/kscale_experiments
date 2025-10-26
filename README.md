# K-Sim Experiments Setup

This repository contains the setup and experiments for training policies in simulation using **K-Sim**, a modular framework built on MuJoCo and JAX for reinforcement learning.

## 🎯 Project Status

### ✅ Completed Setup
- **JAX with GPU Support**: Successfully configured JAX 0.8.0 with CUDA 12 for RTX 4090
- **K-Sim Installation**: Installed ksim 0.2.10 in development mode
- **MuJoCo Integration**: MuJoCo 3.3.7 and MJX (JAX-accelerated) working
- **Performance Validated**: Achieved 13,239 simulation steps/sec (26x real-time with 64 parallel envs)
- **Repository Cloned**: Full ksim repository available with examples and source code

### ⚠️ Known Issues
- **API Incompatibility**: Repository examples are incompatible with released version 0.2.10
  - Negative scale values rejected by validators
  - Missing classes (e.g., `ksim.ClipPositions`)
  - Parameter signature mismatches
- **Examples Won't Run**: The provided walking example requires unreleased API changes

## 🖥️ System Configuration

```
Environment: WSL2 (Linux 6.6.87.2-microsoft-standard-WSL2)
GPU: NVIDIA GeForce RTX 4090
CUDA: 13.0
Driver: 581.15
Python: 3.13
Working Directory: /home/gvenkat/projects/custom/kscale_experiments/ksim
```

## 📦 Installation Summary

### 1. JAX with CUDA Support
```bash
pip install -U "jax[cuda12]"
pip install --upgrade nvidia-cudnn-cu12  # Upgraded to 9.14.0.64
```

### 2. K-Sim Package
```bash
# Clone repository
git clone https://github.com/kscalelabs/ksim

# Install in development mode
pip install -e /home/gvenkat/projects/custom/kscale_experiments/ksim
```

### 3. Dependencies Installed
- **Core**: numpy, scipy, matplotlib
- **Simulation**: mujoco (3.3.7), mujoco-mjx (3.3.7)
- **RL**: optax (0.2.6), xax (0.4.4), equinox (0.13.2)
- **Utilities**: tqdm, tabulate, mediapy
- **Visualization**: kmv (K-Scale Model Viewer)

## 🧪 Verification

### Quick Test
Run the core functionality test to verify your setup:

```bash
python test_core_functionality.py
```

**Expected Output:**
```
✓ JAX Version: 0.8.0
✓ JAX Devices: [CudaDevice(id=0)]
✓ Default Backend: gpu
✓ MuJoCo model loaded
✓ MJX model transferred to GPU
✓ Created 64 parallel environments
✓ JIT-compiled simulation completed
  - Time: ~0.5s for 100 steps × 64 environments
  - Steps/sec: ~13,000+
```

### What Works
1. ✅ **JAX GPU Acceleration**: Full CUDA support on RTX 4090
2. ✅ **MuJoCo Physics**: Loading and simulating physics models
3. ✅ **MJX Integration**: GPU-accelerated physics with JAX
4. ✅ **Vectorized Simulation**: Parallel environment execution
5. ✅ **JIT Compilation**: High-performance compiled simulation code
6. ✅ **K-Sim Core**: Package imports and basic functionality

### What Doesn't Work
1. ❌ **Repository Examples**: Incompatible with released version
2. ❌ **Walking Example**: Multiple API validation errors
3. ❌ **ForcePenalty**: Negative scales not allowed in current version
4. ❌ **AngularVelocityCommand**: Range parameters changed

## 📚 Repository Structure

```
ksim/
├── examples/
│   ├── walking.py              # Humanoid walking example (⚠️ incompatible)
│   ├── kbot/
│   │   ├── train.py            # K-Bot training script
│   │   └── convert.py          # Model conversion utilities
│   └── data/
│       └── scene.mjcf          # MuJoCo scene definition
├── ksim/                       # Core package source
│   ├── task/                   # Task definitions
│   ├── commands.py             # Command generation
│   ├── rewards.py              # Reward functions
│   ├── observations.py         # Observation processing
│   ├── actuators.py            # Actuator models
│   └── ...
├── tests/                      # Test suite
├── setup.py                    # Package configuration
└── pyproject.toml              # Project metadata

Project Root:
├── test_core_functionality.py  # Verification script (✅ works)
├── SETUP_SUMMARY.md            # Detailed setup documentation
└── README.md                   # This file
```

## 🚀 Next Steps

### Option 1: Build Custom Training Scripts
Use the stable k-sim API to create your own training environments:

```python
import ksim
import jax
import mujoco

# Load your MuJoCo model
model = mujoco.MjModel.from_xml_path("path/to/model.xml")

# Use k-sim components:
# - ksim.PhysicsModel
# - ksim.Observations
# - ksim.Rewards
# - ksim.PPOTask
# etc.
```

**Advantages:**
- Full control over implementation
- Avoid API compatibility issues
- Learn k-sim internals

### Option 2: Wait for API Update
Monitor the K-Scale repository for updates:
- Watch for version 0.2.11+ release
- Check GitHub issues for API changes
- Join K-Scale Discord for announcements

**Resources:**
- GitHub: https://github.com/kscalelabs/ksim
- Discord: https://url.kscale.dev/discord
- Docs: https://url.kscale.dev/docs

### Option 3: Use Older Compatible Version
Checkout a specific git tag that matches the released API:

```bash
cd ksim
git tag  # List available versions
git checkout v0.2.10  # Or appropriate tag
```

## 🔧 Troubleshooting

### Issue: Examples fail with validator errors
**Symptom:** `ValueError: 'scale' must be >= 0.0`

**Cause:** Repository examples use unreleased API that allows negative scales

**Solution:** Wait for updated release or build custom scripts using stable API

### Issue: Missing attributes (ClipPositions, etc.)
**Symptom:** `AttributeError: module 'ksim' has no attribute 'ClipPositions'`

**Cause:** Repository is ahead of PyPI release

**Solution:** Use git history to find compatible version or avoid these features

### Issue: CuDNN version mismatch
**Symptom:** `Loaded runtime CuDNN library: 9.1.0 but source was compiled with: 9.8.0`

**Solution:** Already fixed by upgrading:
```bash
pip install --upgrade nvidia-cudnn-cu12
```

## 📊 Performance Benchmarks

From `test_core_functionality.py`:

| Metric | Value |
|--------|-------|
| Parallel Environments | 64 |
| Simulation Steps/sec | 13,239 |
| Speedup vs Real-time | 26x |
| Time for 100 steps | ~0.48s |
| GPU Utilization | Full (CUDA) |

**Hardware:** RTX 4090, WSL2

## 🎓 Learning Resources

### K-Sim Specific
- **Documentation**: Start with the official docs at https://url.kscale.dev/docs
- **Discord Community**: Get help at https://url.kscale.dev/discord
- **Source Code**: Study `ksim/` directory for API usage examples

### Background Knowledge
- **JAX Tutorial**: https://jax.readthedocs.io/en/latest/notebooks/quickstart.html
- **MuJoCo Docs**: https://mujoco.readthedocs.io/
- **MJX Guide**: https://mujoco.readthedocs.io/en/stable/mjx.html
- **PPO Algorithm**: https://spinningup.openai.com/en/latest/algorithms/ppo.html

## 🧩 Example Use Cases (Future)

Once API compatibility is resolved:

1. **Humanoid Locomotion**
   - Train walking/running policies
   - Learn gait patterns
   - Multi-terrain adaptation

2. **Manipulation Tasks**
   - Object grasping
   - Tool use
   - Assembly tasks

3. **Custom Robots**
   - Import your own MJCF models
   - Define custom observations/rewards
   - Train task-specific policies

4. **Sim-to-Real Transfer**
   - Domain randomization
   - Physics parameter variation
   - Robust policy training

## 🛠️ Utility Scripts

### test_core_functionality.py
Comprehensive test of the simulation stack:
- JAX GPU detection
- MuJoCo model loading
- MJX GPU acceleration
- Vectorized simulation
- JIT compilation performance

**Usage:**
```bash
python test_core_functionality.py
```

### SETUP_SUMMARY.md
Detailed documentation including:
- Complete setup steps
- Issue analysis
- Workaround suggestions
- System configuration details

## 📝 API Compatibility Notes

### Validated Changes Needed for Examples

1. **AngularVelocityCommand**
   ```python
   # Current (repository):
   angular_velocity_range=(-0.2, 0.2)

   # Required (v0.2.10):
   angular_velocity_range=(0.0, 0.2)  # Non-negative only
   ```

2. **Reward Scales**
   ```python
   # Current (repository):
   ksim.ForcePenalty(scale=-1e-1)  # Negative scale

   # Required (v0.2.10):
   # Negative scales not allowed - need alternative approach
   ```

3. **Missing Classes**
   - `ksim.ClipPositions` - Not available in v0.2.10
   - `ksim.ClipAccelerationParams` - Not available in v0.2.10

## 🤝 Contributing

If you discover working examples or workarounds:
1. Document them in this README
2. Share on K-Scale Discord
3. Consider creating a GitHub issue/PR

## 📄 License

This project follows the ksim repository license (MIT).

## 🔗 Quick Links

- **K-Sim GitHub**: https://github.com/kscalelabs/ksim
- **K-Scale Labs**: https://www.kscale.dev/
- **Discord**: https://url.kscale.dev/discord
- **Documentation**: https://url.kscale.dev/docs

---

**Last Updated:** October 26, 2025
**K-Sim Version:** 0.2.10 (development install)
**Status:** Environment ready, awaiting API-compatible examples
