# Quick Start Guide

## ✅ What's Ready

Your k-sim environment is fully configured and tested:
- JAX 0.8.0 with CUDA 12 (RTX 4090)
- K-Sim 0.2.10 (development install)
- MuJoCo 3.3.7 + MJX
- Performance: **13,239 steps/sec** (26x real-time, 64 parallel envs)

## 🚀 Getting Started

### 1. Verify Setup
```bash
cd /home/gvenkat/projects/custom/kscale_experiments
python test_core_functionality.py
```

Expected: All tests pass with ✓ marks

### 2. Understand What Works

**✅ Working:**
- JAX GPU acceleration
- MuJoCo physics simulation
- MJX (GPU-accelerated MuJoCo)
- Parallel environments (tested with 64)
- JIT compilation
- K-Sim core imports

**❌ Not Working:**
- Repository examples (API incompatible with v0.2.10)
- `examples/walking.py` - Needs unreleased features

## ⚠️ Important Note

The repository examples require API changes not yet in the released version. You'll see errors like:
- `ValueError: 'scale' must be >= 0.0`
- `AttributeError: module 'ksim' has no attribute 'ClipPositions'`

## 📖 Next Actions

### Option A: Build Custom Scripts
Use the stable k-sim API directly:
```python
import ksim
import mujoco
from mujoco import mjx
import jax

# Your custom training code here
```

Study the k-sim source in `ksim/ksim/` to understand the API.

### Option B: Wait for Update
- Monitor: https://github.com/kscalelabs/ksim
- Watch for v0.2.11+ release
- Join Discord: https://url.kscale.dev/discord

### Option C: Checkout Compatible Version
```bash
cd ksim
git log --oneline  # Find a commit that matches v0.2.10
git checkout <commit-hash>
```

## 📁 Files Created

- **README.md** - Full documentation
- **SETUP_SUMMARY.md** - Detailed setup notes
- **test_core_functionality.py** - Validation script
- **QUICK_START.md** - This file

## 🔗 Resources

- **Docs**: https://url.kscale.dev/docs
- **Discord**: https://url.kscale.dev/discord
- **GitHub**: https://github.com/kscalelabs/ksim

## 🆘 Getting Help

If you encounter issues:
1. Check `SETUP_SUMMARY.md` for detailed troubleshooting
2. Run `python test_core_functionality.py` to verify your stack
3. Ask on K-Scale Discord with error details

---

**Status:** Ready for custom RL experiments with k-sim core API
