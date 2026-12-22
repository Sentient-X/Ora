# Sentient-X arms in Ora

Run the simulator and the model separately. Only the simulator needs the Sentient-X packages.
The policy receives the same three RGB views and 20-value end-effector state as Ora's ABC preset.
The station maps the predictions onto the selected robot in MuJoCo. There is no hardware driver.

## Install and test the station

Start in the Ora repository. Point `SX` to a local SX checkout with its matching
[`packages/sx-embodiments`](https://github.com/Sentient-X/embodiments) populated.
The tested registry revision is
[`cf1b082a`](https://github.com/Sentient-X/embodiments/commit/cf1b082acaf42c3580adb8d1bd290dc05e81e54e).
Use the packages from the same checkout so the registry, contracts and IK solver agree.
The contracts and geometry packages require SX access. No SX source or meshes are bundled here.

```bash
SX=/path/to/sx
uv venv --python 3.12 .venv-sx
uv pip install --python .venv-sx/bin/python --no-sources -r envs/sx-sim/requirements.txt \
  -e "$SX/packages/sx-contracts" -e "$SX/packages/sx-geometry" -e "$SX/packages/sx-embodiments"
.venv-sx/bin/python -m pytest -q ora/tests/playground/test_sx_sim.py
```

On a headless Linux station with GPU rendering, export `MUJOCO_GL=egl` before running tests or the station.
macOS uses CGL. The tests use scripted commands and real meshes. They need no model.

```bash
.venv-sx/bin/python -m ora.playground.station_server --adapter sx_sim --no-view \
  --variant bimanual-b601-dm --task sx_reach --port 8790
```

Choose `bimanual-so101` for the other station. Each process serves one body and one task.
The seed changes the red disk position. The target is 10 cm above its center. Success requires
the measured left grasp point to be within 35 mm for the final three 30 Hz samples.

## Run the policy

Use an existing Ora server with the ABC camera contract, or run the following from
the Ora checkout on a DGX Spark with CUDA 13. The ARM64 path uses Transformers and
the BF16 policy. It reuses Ora's streaming protocol, observation processor, token
constraints and action decoder. It is intended for short lockstep trials. It has an
8,192-token context and a 512-token per-turn limit, and uses Ora's standard repeat guard and adaptive
action temperature. It omits the drafter and operator chat.

```bash
uv venv --python 3.12 .venv-policy
uv pip install --python .venv-policy/bin/python 'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130' \
  --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
uv pip install --python .venv-policy/bin/python 'transformers==5.14.1' 'scipy>=1.17' \
  'safetensors>=0.8' 'pydantic>=2.12' 'websockets>=15' msgpack
uv run --script scripts/playground_models.py --models-dir .cache/models --components policy
OMP_NUM_THREADS=4 .venv-policy/bin/python -m scripts.eval.serve_sx_sim --checkpoint .cache/models/policy
```

Wait for `SIM_READY`. If the GPU is remote, forward its loopback port from the
station host with `ssh -N -L 127.0.0.1:18379:127.0.0.1:18379 user@your-spark`.
Run the headless suite locally in another terminal.

```bash
.venv-sx/bin/python -m ora.playground.suite .cache/b601-trial \
  --suite ora/playground/suites/sx_reach.json --stations 8790 --model 18379
```

Use a new output directory per robot and run. The suite skips existing task and seed
files. Read `sx_reach/seed-000.json` for the registry ID, final distance in meters,
peak per-tick tracking errors in meters and radians, simulated time, and task verdict.
The default budget is 30 chunks, or five simulated seconds. Stop each server with Ctrl-C.

## What the simulation measures

* Registry URDFs supply meshes, joint axes, travel, and B601 finger coupling. The
  station places the pair on a 75 cm table and derives grasp frames from the registry.
  Cameras and starting poses are synthetic. Position servos have nominal gains and
  gravity compensation. The table collides with the arms. Robot self-contact is disabled
  because the imported convex hulls overlap at assembled joints.
* Each five-row chunk shares one captured pose per arm. Translation deltas are meters
  in world axes. Rotation deltas left-multiply the captured rotation. Gripper closure
  runs from zero (open) to one (closed) over the described joint range.
* IK uses each arm's own joint limits and prioritizes position. The SO-101 has five
  arm joints and cannot realize every rotation. Only the playground's 14-value joint
  display pads the missing joint. The solver and simulator use the native coordinates.
* This reach task measures position. It does not establish grasping, collision safety,
  real-time operation, transfer to hardware, or performance on the ABC benchmark.
