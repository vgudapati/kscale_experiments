"""Training script that saves trajectory data for offline visualization."""

import sys
import os
import pickle
from pathlib import Path

# Add ksim directory to path
ksim_path = '/home/gvenkat/projects/custom/kscale_experiments/ksim'
sys.path.insert(0, ksim_path)

# Change to ksim directory
os.chdir(ksim_path)

# Import necessary modules
from unittest.mock import MagicMock
import ksim.task.rl as rl_module
from ksim.task.rl import RLTask
import numpy as np

# Mock the interactive viewer (doesn't work in WSL)
_original_get_default_viewer = rl_module.get_default_viewer

def mock_get_default_viewer(*args, **kwargs):
    """Mock viewer that does nothing"""
    mock_viewer = MagicMock()
    mock_viewer.is_open = False
    mock_viewer.data = MagicMock()
    return mock_viewer

rl_module.get_default_viewer = mock_get_default_viewer

# Replace render_trajectory_video to save trajectory data instead
_original_render_trajectory_video = RLTask.render_trajectory_video

def save_trajectory_data(self, trajectory, markers, viewer, target_fps=None):
    """Save trajectory data to disk for offline visualization."""
    try:
        # Get artifacts directory from config
        artifacts_dir = Path(self.config.artifacts_dir)
        trajectories_dir = artifacts_dir / "trajectories"
        trajectories_dir.mkdir(parents=True, exist_ok=True)

        # Create trajectory filename with step number
        step_num = getattr(self, '_trajectory_counter', 0)
        self._trajectory_counter = step_num + 1

        traj_file = trajectories_dir / f"trajectory_step_{step_num:06d}.pkl"

        # Extract trajectory data
        traj_data = {
            'qpos': np.array(trajectory.qpos),
            'qvel': np.array(trajectory.qvel) if trajectory.qvel is not None else None,
            'step': step_num,
            'fps': target_fps or 30,
        }

        # Save to disk
        with open(traj_file, 'wb') as f:
            pickle.dump(traj_data, f)

        print(f"Saved trajectory data to {traj_file}")

        # Return minimal placeholder video for logger
        return np.zeros((1, 480, 640, 3), dtype=np.uint8), 30

    except Exception as e:
        print(f"Warning: Failed to save trajectory: {e}")
        return np.zeros((1, 480, 640, 3), dtype=np.uint8), 30

RLTask.render_trajectory_video = save_trajectory_data

from examples.kbot.train import HumanoidWalkingTask, HumanoidWalkingTaskConfig

if __name__ == "__main__":
    config = HumanoidWalkingTaskConfig(
        # Training parameters - optimized for speed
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

        # Save trajectory data for offline visualization
        run_mode="train",
        viewer_num_seconds=None,  # No interactive viewer
        valid_every_n_seconds=600,  # Save trajectory every 10 minutes
        disable_multiprocessing=True,
        save_every_n_seconds=300,  # Save checkpoints every 5 minutes

        # Rendering settings (for offline rendering)
        render_width=640,
        render_height=480,
        render_fps=30,
    )

    print("=" * 60)
    print("Starting Running Policy Training")
    print("Trajectory Data Saving Enabled")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Environments: {config.num_envs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Max steps: {config.max_steps}")
    print(f"  Linear velocity: {config.min_linear_velocity}-{config.max_linear_velocity} m/s")
    print(f"  Trajectory saving: every 10 minutes")
    print(f"  Output: trajectories/ subdirectory")
    print("=" * 60)

    HumanoidWalkingTask.launch(config)
