# Visualization Guide for K-Sim Training

## Current Training Status

Training is running with offscreen rendering enabled!

- **Process**: `train_with_visualization.py`
- **Output Directory**: `ksim/examples/kbot/humanoid_walking_task/run_013/`
- **Validation Rendering**: Every 10 minutes
- **GPU**: NVIDIA RTX 4090 (CudaDevice(id=0))

## Where to Find Visualizations

### 1. Trajectory Videos

During training, validation videos will be saved to:
```
ksim/examples/kbot/humanoid_walking_task/run_013/videos/
```

These are rendered every 10 minutes showing the robot's running behavior.

### 2. Checkpoints

Model checkpoints are saved every 5 minutes:
```
ksim/examples/kbot/humanoid_walking_task/run_013/checkpoints/
```

### 3. Training Logs

Real-time training metrics:
```
training_output.log
```

## How the Visualization Works

### Offscreen Rendering
The training now uses MuJoCo's offscreen `Renderer` class instead of an interactive viewer:
- Works in headless WSL2 environment
- No OpenGL/X11 required
- Renders directly to video files
- Resolution: 640x480 at 30 FPS

### What Gets Rendered
- **Trajectory videos**: Show the robot running over ~0.7 second episodes
- **Camera view**: Tracks the robot as it moves
- **Validation frequency**: Every 600 seconds (10 minutes)

## Monitoring Training

### Watch live training progress:
```bash
tail -f training_output.log | grep -E "reward|step"
```

### Check for rendered videos:
```bash
ls -lh ksim/examples/kbot/humanoid_walking_task/run_013/videos/
```

### View latest checkpoint:
```bash
ls -lht ksim/examples/kbot/humanoid_walking_task/run_013/checkpoints/ | head -5
```

## Video Output Format

Videos are saved as:
- **Format**: NumPy arrays converted to video format (MP4 or GIF)
- **Dimensions**: 640 x 480 pixels
- **FPS**: 30 frames per second
- **Content**: Single trajectory showing learned running behavior

## Troubleshooting

### If no videos appear after 10+ minutes:
1. Check training is still running: `ps aux | grep train_with_visualization`
2. Check for errors: `tail -100 training_output.log`
3. Verify output directory exists: `ls ksim/examples/kbot/humanoid_walking_task/run_013/`

### If rendering fails:
- The training will continue (rendering errors are caught)
- Check logs for "Warning: Offscreen rendering failed"
- A placeholder video will be saved instead

## Expected Timeline

- **0-5 min**: JAX compilation (GPU at ~10% utilization)
- **5+ min**: Active training begins (GPU at ~50-80% utilization)
- **10 min**: First validation video rendered
- **20 min**: Second validation video
- **Every 10 min thereafter**: New validation video

## Next Steps

### To visualize current progress:
```bash
# Wait for first validation (10 minutes)
# Then check for videos
find ksim/examples/kbot/humanoid_walking_task/run_013/ -name "*.mp4" -o -name "*.gif"
```

### To export the trained policy:
After training completes or reaches desired performance, use the latest checkpoint to evaluate or deploy the policy.

### To resume from a checkpoint:
```bash
python train_with_visualization.py resume_from=ksim/examples/kbot/humanoid_walking_task/run_013/checkpoints/ckpt.N.bin
```

## Performance Metrics

Training speed with visualization enabled:
- **Steps/sec**: ~0.4-0.5
- **Samples/sec**: ~40,000
- **Estimated time**: ~2 days for 50,000 steps
- **Validation overhead**: ~5-10 seconds per video render

The validation rendering has minimal impact on training speed since it only occurs every 10 minutes.
