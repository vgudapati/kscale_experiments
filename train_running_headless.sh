#!/bin/bash
# Train with headless rendering using OSMesa or EGL

# Try EGL first (faster), fallback to OSMesa if unavailable
export MUJOCO_GL=egl

# If EGL fails, try OSMesa
# export MUJOCO_GL=osmesa

# Run training
python train_running.py
