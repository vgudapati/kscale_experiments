# Training a Running Policy with K-Sim

This guide will help you train a running policy for a humanoid robot using k-sim.

## Quick Start

### Option 1: Train with CPU (Works Now)
```bash
python train_running.py
```

This will start training immediately using CPU. It's slower than GPU but works without additional setup.

### Option 2: Train with GPU (Faster, Requires Setup)

1. Fix CUDA library paths:
```bash
source setup_cuda.sh
```

2. Verify GPU is detected:
```bash
python -c "import jax; print('Devices:', jax.devices())"
```

3. If GPU is detected (should show `GpuDevice`), run training:
```bash
python train_running.py
```

## Training Configuration

The training script (`train_running.py`) is configured for **running** behavior:

### Key Parameters for Running:
- **Linear velocity**: 2.5 - 4.5 m/s (faster than walking: 1.0 - 2.0 m/s)
- **Gait period**: 0.45s (faster than walking: 0.6s)
- **Air time**: 50% (more than walking: 40%)

### Training Settings:
- **CPU mode**: 512 environments, 64 batch size
- **GPU mode**: Can increase to 4096 environments, 512 batch size
- **Max steps**: 50,000 (adjust as needed)

## Customizing the Training

Edit `train_running.py` to adjust:

### Speed Range
```python
min_linear_velocity=2.5,  # Start speed in m/s
max_linear_velocity=4.5,  # Max speed in m/s
```

### Gait Characteristics
```python
gait_period=0.45,         # Time for one gait cycle
air_time_percent=0.5,     # Percentage of time feet are off ground
```

### Training Duration
```python
max_steps=50000,          # Total training steps
save_every_n_epochs=500,  # Checkpoint frequency
```

### Performance (for GPU)
```python
num_envs=4096,            # Parallel environments
batch_size=512,           # Batch size for updates
```

## Monitoring Training

During training, you'll see:
- **Epoch**: Current training iteration
- **Reward**: Average reward (higher is better)
- **Episode length**: How long the robot stays up
- **Success rate**: Percentage of successful runs

### Expected Progress:
1. **Early training (0-5k steps)**: Robot learns to stand
2. **Mid training (5k-20k steps)**: Robot learns to walk
3. **Late training (20k-50k steps)**: Robot learns to run faster

## Output Files

Training creates the following structure:
```
ksim/examples/kbot/humanoid_walking_task/run_NNN/
├── config.yaml          # Training configuration
├── checkpoints/         # Model checkpoints
├── videos/             # Training videos (if enabled)
└── logs/               # Training logs
```

## Troubleshooting

### GPU Not Detected
If JAX shows `CpuDevice` instead of `GpuDevice`:

1. Check CUDA installation:
```bash
nvidia-smi
```

2. Reinstall JAX with CUDA:
```bash
pip install --upgrade "jax[cuda12]"
```

3. Install all CUDA libraries:
```bash
pip install --upgrade nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
```

4. Run the setup script:
```bash
source setup_cuda.sh
```

### Training is Slow
- **On CPU**: This is expected. Consider:
  - Reducing `num_envs` to 256 or 128
  - Reducing `batch_size` to 32
  - Training overnight

- **On GPU**: Should achieve ~13k steps/sec with RTX 4090
  - Check GPU usage with `nvidia-smi`
  - Increase `num_envs` to 4096 if memory allows

### Robot Falls Immediately
This is normal early in training. The robot learns through trial and error:
- First 1000 steps: Learning to balance
- Next 5000 steps: Learning to walk
- After 10000 steps: Should see coordinated movement

### Out of Memory
Reduce these parameters:
```python
num_envs=256,      # Reduce environments
batch_size=32,     # Reduce batch size
```

## Advanced Options

### Resume Training
To resume from a checkpoint:
```python
python train_running.py resume_from=ksim/examples/kbot/humanoid_walking_task/run_000/checkpoints/epoch_1000.pt
```

### Visualize Policy
To watch the trained policy:
```python
python train_running.py run_mode=view checkpoint_path=path/to/checkpoint.pt
```

### Adjust Rewards
Edit the config in `train_running.py`:
```python
# Encourage faster speeds
max_linear_velocity=6.0,  # Very fast running

# Make gait more dynamic
air_time_percent=0.6,     # More flight time
gait_period=0.4,          # Even faster cadence
```

## Performance Tips

### For Maximum Speed (GPU):
1. Increase parallel environments:
   ```python
   num_envs=8192
   ```

2. Use larger batches:
   ```python
   batch_size=1024
   ```

3. Enable compilation cache:
   - JAX will cache compiled functions
   - First run will be slower, subsequent runs faster

### For Stability:
1. Lower learning rate:
   ```python
   learning_rate=1e-4
   ```

2. Increase warmup:
   ```python
   warmup_steps=500
   ```

## Next Steps

After training completes:

1. **Evaluate the policy**: Run with `run_mode=view` to watch performance

2. **Export for deployment**: Save the final model for use on real hardware

3. **Fine-tune**: Adjust rewards and restart training to improve specific behaviors

4. **Sim-to-real**: Use domain randomization for real robot transfer

## References

- K-Sim Documentation: https://url.kscale.dev/docs
- K-Scale Discord: https://url.kscale.dev/discord
- PPO Algorithm: https://spinningup.openai.com/en/latest/algorithms/ppo.html

## Getting Help

If you encounter issues:
1. Check the logs in the run directory
2. Ask on K-Scale Discord
3. Review the example scripts in `ksim/examples/`
