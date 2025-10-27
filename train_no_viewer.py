"""Training script with viewer bypass for headless WSL environment."""

import sys
import os

# Add ksim directory to path
ksim_path = '/home/gvenkat/projects/custom/kscale_experiments/ksim'
sys.path.insert(0, ksim_path)

# Change to ksim directory
os.chdir(ksim_path)

# Monkey-patch the viewer and rendering to bypass visualization
from unittest.mock import MagicMock
import ksim.task.rl as rl_module

# Save original functions
_original_get_default_viewer = rl_module.get_default_viewer

def mock_get_default_viewer(*args, **kwargs):
    """Mock viewer that does nothing"""
    mock_viewer = MagicMock()
    mock_viewer.is_open = False
    mock_viewer.data = MagicMock()  # Provide a mock data object
    return mock_viewer

# Replace with mock
rl_module.get_default_viewer = mock_get_default_viewer

# Also patch the RLTask class to skip video rendering
from ksim.task.rl import RLTask
_original_render_trajectory_video = RLTask.render_trajectory_video

def mock_render_trajectory_video(self, *args, **kwargs):
    """Return a minimal video array and fps to skip rendering"""
    import numpy as np
    # Return a minimal 1-frame video (height=1, width=1, RGB)
    return np.zeros((1, 1, 1, 3), dtype=np.uint8), 30

RLTask.render_trajectory_video = mock_render_trajectory_video

from examples.kbot.train import HumanoidWalkingTask, HumanoidWalkingTaskConfig

if __name__ == "__main__":
    config = HumanoidWalkingTaskConfig(
        # Training parameters
        num_envs=4096,
        batch_size=512,
        num_passes=4,
        rollout_length_frames=24,
        max_steps=50000,

        # Simulation parameters
        iterations=8,
        ls_iterations=8,
        dt=0.004,
        ctrl_dt=0.02,

        # Running-specific parameters
        min_linear_velocity=2.5,
        max_linear_velocity=4.5,
        linear_velocity_accel=5.0,
        angular_velocity_accel=6.28,

        # Gait parameters
        gait_period=0.45,
        air_time_percent=0.5,

        # Training
        learning_rate=3e-4,
        grad_clip=2.0,
        warmup_steps=100,

        # Disable viewer/rendering
        run_mode="train",
        viewer_num_seconds=None,
        valid_every_n_seconds=None,
        disable_multiprocessing=True,
        save_every_n_seconds=300,
    )

    print("=" * 60)
    print("Starting Running Policy Training (No Viewer)")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Environments: {config.num_envs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Max steps: {config.max_steps}")
    print(f"  Linear velocity range: {config.min_linear_velocity} - {config.max_linear_velocity} m/s")
    print(f"  Gait period: {config.gait_period}s")
    print(f"  Air time: {config.air_time_percent * 100}%")
    print("=" * 60)

    HumanoidWalkingTask.launch(config)
