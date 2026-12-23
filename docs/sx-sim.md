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

Choose `bimanual-so101` for the other station. Each process serves one body. The suite selects a task on reset.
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

For five matched trials on the B601-DM, keep the same station and server running.
The suite uses policy seed 10000 plus the scene seed. A seed determines the disk offset.
Each episode resets the model session and simulator.

```bash
.venv-sx/bin/python -m ora.playground.suite .cache/b601-five \
  --suite ora/playground/suites/sx_reach.json --stations 8790 --model 18379 --seeds 0,1,2,3,4
```

Use a new output directory per robot, camera setup and run. The suite skips existing task and seed
files. Read `sx_reach/seed-000.json` for the registry ID, final distance in meters,
peak per-tick tracking errors in meters and radians, simulated time, and task verdict.
The default budget is 30 chunks, or five simulated seconds. Stop each server with Ctrl-C.

## Adapt Ora to the B601-DM reach task

This optional action head is specific to the bimanual B601-DM, the fixed reset pose,
the three aligned cameras and the prompt in `sx_reach`. It works on a stationary red disk.
The head replaces autoregressive action sampling. It leaves Ora’s BF16 weights frozen.

1. At the start of each episode the full Ora transformer processes the three RGB images,
   state and prompt. The head pools the final hidden states of each camera’s image tokens
   and keeps the resulting scene features for the episode.
2. Each subsequent chunk combines that fixed visual estimate with the current measured
   left grasp position. A linear regression learned from demonstrations predicts five
   translation deltas. Its other commands request unchanged rotations, open jaws and
   a stationary right arm. The released FSQ tokenizer encodes and decodes the entire
   chunk, so small residual movements are possible.
3. The simulation runs the same IK and physics as the original policy. The model server
   receives no goal coordinates, success flag or distance. Only the demonstrator and
   the scorer have access to the target.

This is a single-task policy. It cannot track a moving disk after the opening image or
respond to a new prompt. The server checks the prompt and registry body ID at episode start.
The trial records the head file’s SHA-256 under `reach_head_sha256`.

### Generate demonstrations

If you have the fitted head, skip to serving. Otherwise run on the simulator host.

```bash
mkdir -p .cache/reach
.venv-sx/bin/python -m scripts.eval.sx_reach_demos .cache/reach/demos.npz
```

The script uses a 15 × 15 grid of offsets from −80 to +80 mm on each horizontal axis.
Each of the 225 scripted demonstrations supplies the initial JPEG views and eight
measured-state/action pairs. Fitting uses all 1,800 pairs. The evaluation offsets come
from independent seeded draws. Copy the NPZ to the same relative path on the model host.

### Fit and serve

Use the model environment and checkpoint from [Run the policy](#run-the-policy).
Run the two commands below on the model host. The first fits a least-squares feedback
term within demonstrations and a ridge regression on frozen features across scenes.
The second starts the simulation server with the head. Only one server can use port 18379.

```bash
export OMP_NUM_THREADS=4
.venv-policy/bin/python -m scripts.eval.sx_reach --checkpoint .cache/models/policy \
  --demos .cache/reach/demos.npz --output .cache/reach/b601-reach.npz
.venv-policy/bin/python -m scripts.eval.serve_sx_sim --checkpoint .cache/models/policy \
  --reach-head .cache/reach/b601-reach.npz
```

### Check held-out positions

With the B601-DM station running, use the same local port forwarding as above.
Use fresh output directories for each evaluation. Each trial runs for 30 chunks.
The wide task places the disk 50–75 mm from the initial grasp projection, so a
vertical reach alone cannot pass the 35 mm threshold. Both tasks have the same
prompt, target height, scoring rule and physical setup.

```bash
.venv-sx/bin/python -m ora.playground.suite .cache/b601-standard \
  --suite ora/playground/suites/sx_reach.json --stations 8790 --model 18379 \
  --seeds 100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119
.venv-sx/bin/python -m ora.playground.suite .cache/b601-wide \
  --suite ora/playground/suites/sx_reach_wide.json --stations 8790 --model 18379
```

## Camera and grasp alignment

The simulator reads the [YAM station](../serving/sglang/omni_yam/data/mujoco/yam/yam_station_visual.xml)
used by Ora’s [end-effector encoder](../serving/sglang/omni_yam/kinematics.py).
It takes the top camera pose in world coordinates and expresses each wrist camera relative
to its own YAM grasp site. The SX registry supplies each tool’s grasp point, jaw line and
approach direction. The same grasp frame drives the state, IK, camera mount and reach score.

* The three RGB images are 600 × 450 pixels with 58° vertical field of view in the
  `abc-sim` preset. The top camera sits at (0.0860, 0, 1.7043) m.
* The grasp +X axis spans the jaws and +Z points along the approach. Each wrist optical
  center is (1.7, −95, −72.7) mm in its grasp frame. The grasp point projects to pixel
  (294.23, 242.86) before and after arm motion.
* The B601-DM retains its 1 m base spacing and 159.71 mm flange-to-grasp offset. YAM’s
  corresponding measurements are 620 mm and 134.7 mm. At matching pan and pitch,
  the B601-DM and YAM grasp axes already agree. The camera change leaves the starting
  joint positions, target locations and grasp centers intact.

This is an alignment to Ora’s released simulation reference. Actual camera mounts,
lenses and calibration would need separate measurements.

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

## Unadapted B601-DM results on the DGX Spark

The paired comparison used the released BF16 checkpoint with the standard repeat guard,
five seconds per simulation and the same goals under both camera setups.
All ten runs completed. Neither configuration met the hold requirement on any seed.

| Scene seed | Original final error (mm) | Aligned final error (mm) | Aligned ticks with left gripper on table |
| --- | ---: | ---: | ---: |
| 0 | 54.3 | 67.8 | 55 |
| 1 | 208.0 | 108.3 | 35 |
| 2 | 247.1 | 76.5 | 42 |
| 3 | 233.6 | 86.6 | 34 |
| 4 | 227.4 | 49.8 | 48 |

Mean final distance fell from 194.1 to 77.8 mm. Mean absolute height error fell from
189.9 to 39.7 mm while mean horizontal error increased from 31.4 to 61.0 mm.
MuJoCo replay showed left gripper contact with the table on every aligned seed
and none of the original seeds at the 30 Hz samples. Scripted reaches ended within
1.3 mm on all five targets under both setups. The task scores final position only.
A physical deployment would require separate contact and safety qualification.

## Adapted B601-DM results on the DGX Spark

The head fitted on 225 simulated grid placements passed the original five seeds with
3.77 mm mean final error. The two held-out groups below used the same fixed weights.
The seeded reset images differed from the training images, with disk positions inside
the training area. This checks interpolation in a single scene.

| Placement | Seeds | Passes | Mean final error | Worst final error | Trials with table contact |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | 100–119 | 20/20 | 3.91 mm | 8.36 mm | 0 |
| Wide | 300–319 | 20/20 | 4.19 mm | 6.63 mm | 0 |

Each trial used 30 chunks. The shortest final hold was 110 ticks at 30 Hz.
An independent MuJoCo replay checked the recorded poses and scores and monitored both
arms for active table contacts on all 120,000 physics steps. The suite’s built-in
position score alone does not include that check. Five simulated seconds averaged
7.99 seconds of wall time across these 40 trials, with inference on the Spark over
Tailscale and local macOS simulation.

The result is specific to the adapted head, stationary disk, B601-DM and fixed
camera layout. It does not establish grasping, dynamic visual tracking or physical
safety. The head file used for these results has SHA-256
`0e1afb1003bd6cae569d4ea98136084a9a671cb2afae08cd877bb59889bdc920`.

## B601-DM pick and place

The `sx_pick_place` station uses the same three camera mounts. The left gripper
starts vertical and manipulates a free 44 mm, 45 g cube. The right arm stays parked.
Each scene samples the cube and the green circle independently within two 90 mm
squares centered at (460, 410) and (540, 220) mm in world XY. Their centers are
at least 100 mm apart. The circle is a visual marker with radius 65 mm.

The cube falls under gravity. Only contact forces can move it after reset. MuJoCo's
single convex finger hull spans the gap between the rack and fingertip. For cube
contacts we approximate each with two boxes in the native finger frame, retaining
the original hull for table contacts. The pad has a 12 × 16 mm cross section.
The friction coefficient of 1.2, servo gains, part mass and finger approximation
are simulation assumptions. Self-contact remains disabled.

### Policy

The scripted teacher knows both positions. Only training uses the teacher.
For evaluation, the model host gets the prompt, registry identity, three opening
JPEGs and 20 measured state values per episode. It gets no seed, object state,
target coordinates or reward. A single frozen Ora BF16 forward pass embeds each
scene using the same image-token pooling as the reach head.

The new continuous action head learns a temporal basis from demonstration paths
by singular value decomposition. Ridge regression maps the Ora features to the
basis coefficients, predicting 230 left XYZ and jaw closure commands. This
replaces autoregressive action decoding and FSQ quantization. Every five steps
the station subtracts the measured position from the next five absolute commands
to create Ora deltas. Both rotations stay fixed. The batch evaluator uses the
station directly and does not start the streaming server. It cannot visually
replan after the first observation or recover from a moved cube.

### Reproduce

Use the two environments above. Start from the fork root on each machine.
Use a fresh directory per experiment. The following paths assume you transfer
the named NPZ files between hosts with the same relative layout.

On the simulation host, generate a training set. The command fails if any
demonstration fails. For an existing fitted head skip the training commands.

```bash
mkdir -p pick
.venv-sx/bin/python -m scripts.eval.sx_pick_sim demos pick/train.npz --first 30000 --count 320
```

Copy `train.npz` to the Spark. Run the following on the Spark with the pinned
BF16 checkpoint. Keep the feature file to refit without re-encoding the images.

```bash
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
.venv-policy/bin/python -m scripts.eval.sx_pick_policy embed pick/train.npz pick/train_features.npz \
  --checkpoint .cache/models/policy
.venv-policy/bin/python -m scripts.eval.sx_pick_policy fit pick/train_features.npz pick/head.npz \
  --demos pick/train.npz
```

On the simulation host, capture a disjoint group of reset observations.
Use seeds 5000–5031 for development. Reserve fresh seeds after changing the policy.

```bash
.venv-sx/bin/python -m scripts.eval.sx_pick_sim views pick/views.npz --first 7000 --count 40
```

Send only `views.npz` for this evaluation. On the Spark, use the frozen head.

```bash
.venv-policy/bin/python -m scripts.eval.sx_pick_policy embed pick/views.npz pick/features.npz \
  --checkpoint .cache/models/policy
.venv-policy/bin/python -m scripts.eval.sx_pick_policy predict pick/features.npz pick/paths.npz \
  --head pick/head.npz
```

Return `paths.npz` to the original simulation host. Regenerated JPEG bytes and
state must match the inputs exactly. The second run rotates predictions by one
episode while retaining all physics and scoring rules.

```bash
.venv-sx/bin/python -m scripts.eval.sx_pick_sim evaluate pick/eval --first 7000 --count 40 \
  --views pick/views.npz --predictions pick/paths.npz
.venv-sx/bin/python -m scripts.eval.sx_pick_sim evaluate pick/control --first 7000 --count 40 \
  --views pick/views.npz --predictions pick/paths.npz --shuffle
```

Each directory contains the per-seed trial JSON and a JSONL record of the 46
chunks, anchors, measured poses and scores. Elapsed seconds measure execution
of a precomputed trajectory in the simulator. They exclude GPU inference.

### Scoring

Both fingers must contact the cube as it rises 50 mm within 30 mm XY of its
start, carry it at that height to within 30 mm XY of the goal and lower it
there to within 12 mm of resting height. Contact continuity and robot-table
collisions are checked at 600 Hz. To pass, the cube must end on the table
inside the 30 mm tolerance, free of robot contact, with the gripper more than
100 mm above the table, speed below 20 mm/s and spin below 0.3 rad/s for at
least 15 consecutive 30 Hz ticks. A robot-table strike disqualifies the trial.

### Spark evaluation

The same four-component head passed 32/32 development scenes. Two held-out
groups followed, with no update to the policy between them. To reproduce the
second group, change the start to 7040 and the count to 60 for both capture
and evaluation, using fresh filenames. All 452 opening JPEG triples across
training, development and evaluation were distinct. The initial state was
constant. The model was Amazon-FAR/Ora-BF16 at revision
`88b958391af7f29bcbbd166727d104d45391b713`. The fitted head had SHA-256
`114d879222cbb48991ed825a5b59887ceaded8312d54938449c887a07f4beed5`.

| Input | Seeds | Passed | Mean XY error | Worst XY error |
| --- | --- | ---: | ---: | ---: |
| Matched | 7000–7039 | 40/40 | 3.63 mm | 8.96 mm |
| Matched | 7040–7099 | 60/60 | 4.58 mm | 16.52 mm |
| Rotated one scene | 7000–7039 | 2/40 | 165.11 mm | 267.28 mm |

The control leaves the state, prompt and score unchanged. The gap shows that
scene-specific predictions matter. The result covers new positions within
the two training regions for this fixed cube, scene, camera setup and prompt.
It does not establish zero-shot Ora performance, two-arm cooperation, new
objects, real-time execution or transfer to hardware.

An independent replay verified the 300 input JPEGs, 100 states and 4,600
executed chunks against the predictions. Across 460,000 simulated physics
steps, all 100 trials maintained a two-finger grasp through transport, with
zero robot-table contacts. The smallest peak lift was 109.14 mm. Each cube
settled for 23 ticks with the gripper clear. The average final XY error was
4.20 mm. The shuffled control produced four trials with robot-table contact.
