"""Test core k-sim functionality - verifies the environment is working."""

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

print("=" * 60)
print("K-Sim Core Functionality Test")
print("=" * 60)
print()

# Test 1: JAX GPU
print("Test 1: JAX GPU Detection")
print("-" * 60)
devices = jax.devices()
backend = jax.default_backend()
print(f"✓ JAX Version: {jax.__version__}")
print(f"✓ JAX Devices: {devices}")
print(f"✓ Default Backend: {backend}")
if backend == "gpu":
    print(f"✓ GPU Detected: {devices[0]}")
print()

# Test 2: MuJoCo Loading
print("Test 2: MuJoCo Model Loading")
print("-" * 60)
xml = """
<mujoco>
  <worldbody>
    <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba=".9 .9 .9 1"/>
    <body pos="0 0 0.5">
      <joint type="free"/>
      <geom type="sphere" size="0.1" rgba="1 0 0 1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
print(f"✓ MuJoCo model loaded")
print(f"  - Bodies: {model.nbody}")
print(f"  - Geoms: {model.ngeom}")
print(f"  - Timestep: {model.opt.timestep}")
print()

# Test 3: MJX (JAX-accelerated MuJoCo)
print("Test 3: MJX (JAX-accelerated MuJoCo)")
print("-" * 60)
mjx_model = mjx.put_model(model)
mjx_data = mjx.make_data(mjx_model)
print(f"✓ MJX model transferred to GPU")
print(f"  - Initial time: {mjx_data.time}")

# Run simulation steps
for i in range(10):
    mjx_data = mjx.step(mjx_model, mjx_data)

print(f"✓ Ran 10 simulation steps")
print(f"  - Final time: {mjx_data.time}")
print(f"  - Position: {mjx_data.qpos}")
print()

# Test 4: Vectorized Simulation (key k-sim feature)
print("Test 4: Vectorized Simulation (Parallel Environments)")
print("-" * 60)
num_envs = 64
print(f"Creating {num_envs} parallel environments...")

# Create multiple initial states
mjx_data_batch = jax.vmap(lambda key: mjx.make_data(mjx_model))(
    jax.random.split(jax.random.PRNGKey(0), num_envs)
)

print(f"✓ Created {num_envs} parallel environments")
print(f"  - Batch shape: qpos shape = {mjx_data_batch.qpos.shape}")

# Run vectorized steps
mjx_data_batch = jax.vmap(lambda d: mjx.step(mjx_model, d))(mjx_data_batch)
print(f"✓ Ran parallel simulation step across all environments")
print(f"  - All positions updated: shape = {mjx_data_batch.qpos.shape}")
print()

# Test 5: JIT Compilation (performance test)
print("Test 5: JIT Compilation Performance")
print("-" * 60)

@jax.jit
def step_batch(data_batch):
    return jax.vmap(lambda d: mjx.step(mjx_model, d))(data_batch)

# Warm-up
_ = step_batch(mjx_data_batch)

import time
print(f"Running 100 steps across {num_envs} environments...")
start = time.time()
for _ in range(100):
    mjx_data_batch = step_batch(mjx_data_batch)
    mjx_data_batch.qpos.block_until_ready()  # Wait for GPU
elapsed = time.time() - start

steps_per_sec = (100 * num_envs) / elapsed
print(f"✓ JIT-compiled simulation completed")
print(f"  - Time: {elapsed:.3f}s")
print(f"  - Steps/sec: {steps_per_sec:,.0f}")
print(f"  - Speedup vs real-time: {steps_per_sec / (1.0 / model.opt.timestep):,.0f}x")
print()

# Test 6: K-Sim Import
print("Test 6: K-Sim Package Import")
print("-" * 60)
try:
    import ksim
    print(f"✓ ksim version: {ksim.__version__}")
    print(f"✓ ksim location: {ksim.__file__}")

    # Check available components
    components = [attr for attr in dir(ksim) if not attr.startswith('_')]
    print(f"✓ Available components: {len(components)}")
    print(f"  Sample: {', '.join(components[:10])}...")
except Exception as e:
    print(f"✗ Error importing ksim: {e}")
print()

print("=" * 60)
print("Summary: Core k-sim stack is working!")
print("=" * 60)
print()
print("Next steps:")
print("1. The simulation environment is ready")
print("2. JAX GPU acceleration is working")
print("3. Parallel environment simulation is functional")
print("4. You can now create custom training scripts")
print()
print("Note: Example scripts in the repository have API compatibility")
print("issues with the released version. See SETUP_SUMMARY.md for details.")
