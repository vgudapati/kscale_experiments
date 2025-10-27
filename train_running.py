"""Training script for a running policy using k-sim.

This script trains a humanoid robot to run at high speeds using PPO.
Based on the kbot training example but optimized for running behavior.
"""

import sys
import os

# Add ksim directory to path so we can import examples
ksim_path = '/home/gvenkat/projects/custom/kscale_experiments/ksim'
sys.path.insert(0, ksim_path)

# Change to ksim directory so relative paths work
original_dir = os.getcwd()
os.chdir(ksim_path)

from examples.kbot.train import HumanoidWalkingTask, HumanoidWalkingTaskConfig


if __name__ == "__main__":
    # Configuration optimized for running (higher velocities than walking)
    config = HumanoidWalkingTaskConfig(
        # Training parameters - GPU optimized
        num_envs=4096,  # Full GPU performance
        batch_size=512,  # Full GPU batch size
        num_passes=4,
        rollout_length_frames=24,
        max_steps=50000,  # Train for 50k steps

        # Simulation parameters
        iterations=8,
        ls_iterations=8,
        dt=0.004,
        ctrl_dt=0.02,

        # Running-specific parameters (higher velocities than default walking)
        min_linear_velocity=2.5,  # Minimum running speed: 2.5 m/s
        max_linear_velocity=4.5,  # Maximum running speed: 4.5 m/s (faster than walking)
        linear_velocity_accel=5.0,
        angular_velocity_accel=6.28,  # 360 degrees/s

        # Gait parameters for running (shorter contact time)
        gait_period=0.45,  # Faster gait cycle for running
        air_time_percent=0.5,  # More air time for running vs walking

        # Reward scaling
        learning_rate=3e-4,
        grad_clip=2.0,
        warmup_steps=100,

        # Visualization - disable for headless training in WSL
        run_mode="train",  # Training mode (not viewer mode)
        viewer_num_seconds=None,  # Disable viewer completely
        valid_every_n_seconds=None,  # Disable validation rendering
        disable_multiprocessing=True,

        # Save checkpoints more frequently
        save_every_n_seconds=300,  # Save every 5 minutes
    )

    print("=" * 60)
    print("Starting Running Policy Training")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Environments: {config.num_envs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Max steps: {config.max_steps}")
    print(f"  Linear velocity range: {config.min_linear_velocity} - {config.max_linear_velocity} m/s")
    print(f"  Gait period: {config.gait_period}s")
    print(f"  Air time: {config.air_time_percent * 100}%")
    print("=" * 60)

    # Launch training
    HumanoidWalkingTask.launch(config)
