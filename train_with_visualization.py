"""Training script with offscreen rendering for headless WSL environment."""

import sys
import os

# Add ksim directory to path
ksim_path = '/home/gvenkat/projects/custom/kscale_experiments/ksim'
sys.path.insert(0, ksim_path)

# Change to ksim directory
os.chdir(ksim_path)

# Import necessary modules
from unittest.mock import MagicMock
import ksim.task.rl as rl_module
from ksim.task.rl import RLTask
import mujoco
import numpy as np
import jax.numpy as jnp

# Mock the interactive viewer (doesn't work in WSL)
_original_get_default_viewer = rl_module.get_default_viewer

def mock_get_default_viewer(*args, **kwargs):
    """Mock viewer that does nothing"""
    mock_viewer = MagicMock()
    mock_viewer.is_open = False
    mock_viewer.data = MagicMock()
    return mock_viewer

rl_module.get_default_viewer = mock_get_default_viewer

# Replace render_trajectory_video with offscreen rendering
_original_render_trajectory_video = RLTask.render_trajectory_video

def offscreen_render_trajectory_video(self, trajectory, markers, viewer, target_fps=None):
    """Render trajectory video using offscreen rendering."""
    try:
        # Get trajectory data
        qpos = np.array(trajectory.qpos)
        num_frames = qpos.shape[0]

        # Get mj_model from viewer if available, otherwise create from config
        if hasattr(viewer, 'model') and viewer.model is not None:
            mj_model = viewer.model
        else:
            # Viewer is mocked, need to load model
            import asyncio
            import ksim
            mjcf_path = asyncio.run(ksim.get_mujoco_model_path("kbot-headless", name="robot"))
            mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))

        # Create MuJoCo data object
        mj_data = mujoco.MjData(mj_model)

        # Create offscreen renderer
        width = self.config.render_width
        height = self.config.render_height
        renderer = mujoco.Renderer(mj_model, height=height, width=width)

        # Configure camera
        renderer.update_scene(mj_data, camera=self.config.render_camera_name or "track")

        # Render frames
        frames = []
        for i in range(num_frames):
            # Set state
            mj_data.qpos[:] = qpos[i]
            if trajectory.qvel is not None:
                qvel = np.array(trajectory.qvel)
                mj_data.qvel[:] = qvel[i]

            # Forward kinematics
            mujoco.mj_forward(mj_model, mj_data)

            # Render
            renderer.update_scene(mj_data)
            frame = renderer.render()
            frames.append(frame)

        # Stack frames into video array
        video = np.stack(frames, axis=0)  # Shape: (num_frames, height, width, 3)

        # Calculate FPS
        if target_fps is None:
            target_fps = int(1.0 / mj_model.opt.timestep)

        print(f"Rendered {num_frames} frames at {width}x{height}, {target_fps} fps")

        return video, target_fps

    except Exception as e:
        print(f"Warning: Offscreen rendering failed: {e}")
        print(f"Returning minimal video placeholder")
        # Return minimal placeholder
        return np.zeros((1, 480, 640, 3), dtype=np.uint8), 30

RLTask.render_trajectory_video = offscreen_render_trajectory_video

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

        # Enable rendering for validation
        run_mode="train",
        viewer_num_seconds=None,  # No interactive viewer
        valid_every_n_seconds=600,  # Render validation video every 10 minutes
        disable_multiprocessing=True,
        save_every_n_seconds=300,  # Save checkpoints every 5 minutes

        # Rendering settings
        render_width=640,
        render_height=480,
        render_fps=30,
    )

    print("=" * 60)
    print("Starting Running Policy Training with Offscreen Rendering")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Environments: {config.num_envs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Max steps: {config.max_steps}")
    print(f"  Linear velocity range: {config.min_linear_velocity} - {config.max_linear_velocity} m/s")
    print(f"  Gait period: {config.gait_period}s")
    print(f"  Air time: {config.air_time_percent * 100}%")
    print(f"  Validation rendering: every 10 minutes")
    print("=" * 60)

    HumanoidWalkingTask.launch(config)
