"""Offline script to render saved trajectories as videos.

This script can be run on a machine with display support to visualize
trajectories saved during training.
"""

import sys
import os
import pickle
import argparse
from pathlib import Path
import asyncio

# Add ksim directory to path
ksim_path = '/home/gvenkat/projects/custom/kscale_experiments/ksim'
sys.path.insert(0, ksim_path)

import mujoco
import numpy as np
import imageio
import ksim


def render_trajectory_to_video(traj_data, mj_model, output_file, width=640, height=480):
    """Render a trajectory to a video file."""
    qpos = traj_data['qpos']
    qvel = traj_data['qvel']
    fps = traj_data.get('fps', 30)

    num_frames = qpos.shape[0]

    # Create MuJoCo data
    mj_data = mujoco.MjData(mj_model)

    # Create renderer
    renderer = mujoco.Renderer(mj_model, height=height, width=width)

    # Render frames
    frames = []
    for i in range(num_frames):
        # Set state
        mj_data.qpos[:] = qpos[i]
        if qvel is not None:
            mj_data.qvel[:] = qvel[i]

        # Forward kinematics
        mujoco.mj_forward(mj_model, mj_data)

        # Render
        renderer.update_scene(mj_data)
        frame = renderer.render()
        frames.append(frame)

    # Save as video
    imageio.mimsave(output_file, frames, fps=fps)
    print(f"Saved video: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Render saved trajectories")
    parser.add_argument('run_dir', type=str, help="Path to run directory (e.g., ksim/examples/kbot/humanoid_walking_task/run_013)")
    parser.add_argument('--width', type=int, default=640, help="Video width")
    parser.add_argument('--height', type=int, default=480, help="Video height")
    parser.add_argument('--all', action='store_true', help="Render all trajectories")
    parser.add_argument('--latest', action='store_true', help="Render only the latest trajectory")

    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    traj_dir = run_dir / "trajectories"

    if not traj_dir.exists():
        print(f"Error: Trajectory directory not found: {traj_dir}")
        return

    # Load MuJoCo model
    print("Loading MuJoCo model...")
    mjcf_path = asyncio.run(ksim.get_mujoco_model_path("kbot-headless", name="robot"))
    mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))

    # Find trajectory files
    traj_files = sorted(traj_dir.glob("trajectory_step_*.pkl"))

    if not traj_files:
        print(f"No trajectory files found in {traj_dir}")
        return

    if args.latest:
        traj_files = [traj_files[-1]]
    elif not args.all:
        # Ask user which to render
        print(f"Found {len(traj_files)} trajectories")
        print("Use --all to render all, or --latest for the most recent")
        return

    # Create videos directory
    videos_dir = run_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    # Render each trajectory
    for traj_file in traj_files:
        print(f"Rendering {traj_file.name}...")

        # Load trajectory data
        with open(traj_file, 'rb') as f:
            traj_data = pickle.load(f)

        # Create output filename
        step = traj_data['step']
        output_file = videos_dir / f"trajectory_step_{step:06d}.mp4"

        # Render
        render_trajectory_to_video(
            traj_data,
            mj_model,
            output_file,
            width=args.width,
            height=args.height
        )

    print(f"\nRendered {len(traj_files)} videos to {videos_dir}")


if __name__ == "__main__":
    main()
