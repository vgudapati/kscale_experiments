# Quick Start: Train a Running Policy

## ✅ GPU is Now Working!

Your environment is configured and ready to train on GPU.

## Start Training (One Command)

```bash
cd /home/gvenkat/projects/custom/kscale_experiments
./start_training.sh
```

This single command will:
1. Set up CUDA environment automatically
2. Verify GPU is detected
3. Start training with 4096 parallel environments
4. Train a running policy (2.5-4.5 m/s)

## What to Expect

### Training Speed
- **GPU (RTX 4090)**: ~13,000 simulation steps/sec
- **Training duration**: ~1-2 hours for 50,000 steps

### Training Progress
Watch for these milestones:
- **0-5k steps**: Robot learns to balance and stand
- **5k-15k steps**: Walking behavior emerges
- **15k-30k steps**: Running starts to develop
- **30k-50k steps**: Fast, stable running

### Output Location
Training saves to:
```
ksim/examples/kbot/humanoid_walking_task/run_XXX/
├── checkpoints/     # Model checkpoints (every 5 min)
├── config.yaml      # Training configuration
└── logs/           # Training metrics
```

## Monitor Training

### Real-time Logs
```bash
tail -f /home/gvenkat/projects/custom/kscale_experiments/ksim/examples/kbot/humanoid_walking_task/run_*/logs/*.log
```

### GPU Usage
```bash
watch -n 1 nvidia-smi
```

## Customize Training

### Faster Running
Edit `train_running.py`:
```python
max_linear_velocity=6.0,  # Increase max speed
gait_period=0.35,         # Faster cadence
```

### Longer Training
```bash
./start_training.sh max_steps=100000
```

### Different Robot Behavior
```python
air_time_percent=0.6,     # More dynamic/jumpy
min_linear_velocity=3.5,  # Always fast
```

## Troubleshooting

### GPU Not Detected
```bash
source setup_cuda.sh
python -c "import jax; print(jax.devices())"
# Should show: [CudaDevice(id=0)]
```

### Out of Memory
Reduce environments in `train_running.py`:
```python
num_envs=2048,    # Half environments
batch_size=256,   # Half batch size
```

### Training Stops/Crashes
Resume from checkpoint:
```bash
./start_training.sh resume_from=ksim/examples/kbot/humanoid_walking_task/run_XXX/checkpoints/latest.pt
```

## Performance Tips

### Maximum Speed
- GPU: RTX 4090 can handle 8192 environments
- Edit `train_running.py`: `num_envs=8192`

### Save Disk Space
- Checkpoints save every 5 minutes
- Adjust in `train_running.py`: `save_every_n_seconds=600`

## Next Steps After Training

### View Trained Policy
```bash
python train_running.py run_mode=view checkpoint_path=ksim/examples/kbot/humanoid_walking_task/run_XXX/checkpoints/final.pt
```

### Export Model
The checkpoints are standard PyTorch files, ready for deployment.

### Continue Training
Start from a checkpoint to train longer or fine-tune:
```bash
./start_training.sh resume_from=path/to/checkpoint.pt max_steps=100000
```

## Technical Details

- **Model**: 9.7M parameters (Actor-Critic with LSTM)
- **Algorithm**: PPO (Proximal Policy Optimization)
- **Physics**: MuJoCo with GPU acceleration (MJX)
- **Observations**: IMU, joint states, contact sensors
- **Actions**: Joint position targets (20 DOF humanoid)

## Getting Help

- Check logs for errors
- Review TRAINING_GUIDE.md for detailed info
- K-Scale Discord: https://url.kscale.dev/discord
