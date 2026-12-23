# Sentient-X arms in Ora

Run the simulator and the model separately. Only the simulator needs the Sentient-X packages.
The policy receives the same three RGB views and 20-value end-effector state as Ora's ABC preset.
The station maps the predictions onto the selected robot in MuJoCo. There is no hardware driver.

For free instructions, follow [native Ora](#use-native-ora-on-different-robot-bodies) after setup.

## Install and test the station

Start in the Ora repository. Point `SX` to a local SX checkout with its matching
[`packages/sx-embodiments`](https://github.com/Sentient-X/embodiments) populated.
For the native three-body evaluation we used SX at `48886234` with registry
[`fc3ed20e`](https://github.com/Sentient-X/embodiments/commit/fc3ed20e26a9b9d8e78b3e77d22faf11316fcd1e).
The earlier fitted-head experiments used `cf1b082a`.
Use the packages from the same checkout so the registry, contracts and IK solver agree.
The contracts and geometry packages require SX access. No SX source or meshes are bundled here.

```bash
SX=/path/to/sx
uv venv --python 3.12 .venv-sx
uv pip install --python .venv-sx/bin/python --no-sources -r envs/sx-sim/requirements.txt \
  -e "$SX/packages/sx-contracts" -e "$SX/packages/sx-geometry" -e "$SX/packages/sx-embodiments"
.venv-sx/bin/python -m pytest -q ora/tests/playground/test_sx_{sim,transfer}.py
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
8,192-token context and a 2,048-token text budget, and uses Ora's standard repeat guard and adaptive
action temperature. The head-free backend supports operator chat and assistant prefill.
The drafter is omitted. Video attachments require TorchCodec and have not been
qualified on this Spark.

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

## Use native Ora on different robot bodies

Start the BF16 server above without a head argument. On the simulation host, run
these commands at the fork root. The client uses a fresh output file per run.

```bash
mkdir -p .cache/native
for robot in bimanual-b601-dm bimanual-piper sentient-static-upper-body; do
  .venv-sx/bin/python -m scripts.eval.sx_native --variant "$robot" \
    --prompt 'Pick up the red cube with the left gripper and place it on the green circle.' \
    --seed 54 --chunks 30 --output ".cache/native/$robot.jsonl"
done
```

The default scene has a randomized free cube and a visual target. Change
`--prompt` to give a different instruction. To change the objects, pass a
passive MJCF file in metres, with the working surface at world Z = 0.75 m.
For example, this changes the scene, instruction and mid-episode question.

```bash
.venv-sx/bin/python -m scripts.eval.sx_native --variant bimanual-piper \
  --scene envs/sx-sim/objects.xml --seed 127 --chunks 7 \
  --prompt 'Reach toward the cylinder with the hand closest to it.' \
  --chat 'What color is the cylinder? Answer in one word.' \
  --output .cache/native/cylinder.jsonl
```

For a paired check, copy the XML and move the cylinder from Y = −0.21 m
to +0.21 m. Move the bar from +0.20 m to −0.20 m and set the cylinder
RGBA to `0.94 0.03 0.04 1`. Keep the text and seed the same and choose a
fresh output file. Score the color reply and the hand motion independently.

The scene owns objects only. The station owns the robot, table, lighting,
cameras, actuators and physics clock. Object names get a `scene/` prefix.
The loader maps colliding props into the cell's contact groups. Leave out
the robot, cameras, keyframes and actuators. The seed controls sampling
and default object placement. A supplied XML defines its own initial poses.

### Where the transfer happens

- **Model** — `StreamingPolicyClient` opens one session with the registry
  identity and user instruction. Ora sees three RGB images and a measured
  20-value state. It retains its native reasoning, operator turns, recurrent
  state, FSQ action decoder and task-done signal. The Spark server runs
  the released BF16 weights on the GB10. No per-task training, trajectory
  retrieval or target coordinates enter the model path.
- **Cell** — `sx_body.py` defines a fixed mount and native joint solution for
  each body. The reference is the pair of measured YAM grasp poses from
  `HOME_Q` and the bundled station MJCF. Both wrist cameras follow their
  registry-derived grasp frames. The top camera stays in the world frame.
  The native client renders a virtual YAM pair for the policy cameras.
  The operator views, contact geometry and joint feedback stay native.
- **Action** — `Transfer.encode` reads the measured left and right hand
  poses and normalized closures. `Transfer.targets` consumes the
  five native action rows, their measured anchor, the current robot
  coordinates and the local depth correction described below. It uses world translation deltas, left-multiplied rotation
  deltas and joint-limited IK. The next observation is taken at the start
  of execution of the preceding chunk, as in ABC lockstep. The original
  14-value playground joint preview is display-only. The upper body's
  seventh arm joints, neck and torso remain in the full state and logs.
- **Evidence** — JSONL records the checkpoint, prompt, embodiment, action
  chunks, measured states, maximum IK residuals, tracking errors, table
  contact and termination reason. A chunk budget is a time limit. Even a
  model-done signal requires an independent check of the task outcome.
  The open workspace never assigns a generic success score.

| Variant | Native control | Simulation assumptions |
| --- | --- | --- |
| `bimanual-b601-dm` | Two six-axis arms, one jaw leader per side | The registry defines the base spacing. Separate rack and pad collision boxes preserve the gap between fingers. |
| `bimanual-piper` | Two AgileX PiPER bodies composed through SX, each with a mirrored jaw follower | Ora expects two arm observations. This cell needs a pair, with bases at Y = ±0.31 m. |
| `sentient-static-upper-body` | Seven joints per arm, four finger joints, torso and six neck joints | The two fingers share a normalized travel fraction with opposite signs. Torso yaw stays at zero. The neck is parked clear of the top view. The clamp is 0.20 m below the working surface, behind the table edge. This is a development body. |

To bring up another compatible pair, register or compose it in SX, obtain
the jaw frames and choose the camera roll sign, then solve both arm homes
against the same YAM reference. Check the travel of every finger, sample the
usable task volume and inspect the actual images. Matching home alone does
not ensure the arms reach the work surface. Run `test_sx_transfer.py` to
check home, wrist and top extrinsics, independent arm motion, native joint
coverage, gripper mapping and invariance of commands under scene changes.

For the static body we compared seven candidate base mounts offline, each
with the same reference grasp poses at home. We replayed ten chunks each
from two development instructions on seed 53. Changing the base from
X = −0.11 m at table height to X = 0 m and 0.20 m below the table reduced
the two worst position residuals from 70.6 and 54.5 mm to 8.1 and 5.3 mm.
The mount stayed fixed for the subsequent cube and cylinder runs.

### Calibrate contact across arms

The open workspace retains the frozen BF16 checkpoint and the standard ABC
stream. The default workspace transfers absolute grasp targets with a
table clearance constraint. For the **assisted RGB-D simulation**, pass
`--depth-alignment` to the native client or suite. The controller then
uses the first overhead depth frame in addition to the known table height.
In both cases Ora receives three RGB views and proprioception. No episode labels, body poses of props, rewards, goals,
contact sensors, text parsing or fitted action heads feed that controller.

1. The YAM fingertip mesh extends about 10 mm past its declared grasp
   site. We measured the native distal mesh vertices along the registry
   approach axis. We shifted the B601-DM and static grasp sites back 10 mm
   and the PiPER site forward 20.8 mm. We then solved both homes against
   YAM again. Wrist cameras follow those adjusted frames.
2. The policy scale represents a 95 mm fully open span. B601-DM can span
   143 mm and uses the central 95 mm. The static hands use equal opposing
   angular excursions with a nominal 100 mm lever. Their linear closure
   fraction approximates pad travel. PiPER saturates at 70 mm and reports
   0.263 closure there. The direct jaw mapping keeps a command of 0.263 open. The optional
   contact pressure assistance below can override this.
3. The position controller interpolates 30 Hz target knots at 600 Hz.
   The follower constraint uses a 4 ms time constant. Servo gains and
   finger armatures are simulation assumptions. There are no measured motor
   limits or hardware verification behind these settings.
4. With alignment enabled, the controller backprojects depth, rejects the table and tall surfaces,
   and records compact connected patches. For a nearly downward, open
   approach within 75 mm of a patch it can center the jaws and deepen
   shallow engagement by up to 20 mm. Once acquired, alignment persists
   to 85 mm or a 60° tilt from vertical. A rate limit of 7.5 mm per
   30 Hz target applies to changes in this correction. A separate
   floor constraint accounts for tilted fingertips. The controller can
   change the realized motion substantially. The policy controls which
   hand moves, orientation, closure, lift, carry and release. The patch
   map is static per reset. Occlusion, clutter and moved objects can
   invalidate it. This approach assumes stationary tabletop objects on
   first approach.
5. The workspace limits the largest arm joint command change to 0.125 rad
   per 30 Hz row. It scales each arm vector uniformly against the previous
   command, including across chunks. The logged IK residual is measured
   before this change. Tracking error compares the realized hand pose to
   the original goal. This limit only concerns commanded positions.
   It cannot guarantee joint speeds, clearance or safety. The simulator
   excludes robot self-collision and uses simplified contact geometry.

### What the policy sees

By default, the native evaluation client calls `station.views(canonical=True)`.
`ReferenceViews` uses the measured openings to render YAM fingertips in
the two wrist images. For the overhead view it solves YAM joint angles
from the two measured poses. The native and virtual arms share the same
pose solver but use separate MuJoCo states. If either position differs
by more than 5 mm or the Frobenius distance between rotation matrices
exceeds 0.12, the policy sees the original overhead image. The cumulative
fallback count is logged as `overhead_fallbacks`.

A depth comparison composites the rendered arms with the scene. The
simulator can render the table behind an occluding native arm or head.
A physical camera would need another way to recover those pixels.
When enabled, alignment uses the unmodified native depth image.
Calling `station.views()` returns the three native RGB images.

### Visual activation steering

The optional [steering weights](../envs/sx-sim/steering-v1.npz) adapt
three native RGB views to frozen Ora. At inference there is no virtual
arm, segmentation mask or object pose in this visual path. The usual
measured-anchor conversion still runs. The separate contact adapter can
also run on the station with its initial depth image.

**Which distribution?** We can render the same simulated pose twice,
once with the target body and once with the YAM reference above. We use
the latter as a proxy for how the training embodiment looks. We have
no measurement of the original training corpus distribution. This
experiment isolates the appearance gap left after aligning camera
geometry and grasp frames.

Ora merges each camera into a 14 by 19 grid of 4096-dimensional visual
tokens. For token `h`, the server applies

```text
h' = h + (h @ down + bias[body, camera, position]) @ up
```

The shared matrices and body-specific offsets have 508,128 parameters
at rank 48. Reduced-rank ridge regression fits the YAM minus native
residual with a regularized positional intercept. Only image pairs
enter the regression. There are no instructions, actions, rewards or
task labels in the loss. The hook applies at the final vision merger
on observation turns. The policy, text decoder and action codec stay
frozen. No LoRA weights are merged into the checkpoint.

#### Run with native views

On the model host, use the policy environment from [setup](#run-the-policy).
Start a fresh server on loopback.

```bash
.venv-policy/bin/python -m scripts.eval.serve_sx_sim --checkpoint .cache/models/policy \
  --steering envs/sx-sim/steering-v1.npz --port 18407
```

Forward the port with `ssh -N -L 127.0.0.1:18407:127.0.0.1:18407 dgx` when
using the Spark. From a separate station terminal, run any instruction.

```bash
mkdir -p .cache/native
.venv-sx/bin/python -m scripts.eval.sx_native --variant bimanual-piper \
  --model ws://127.0.0.1:18407 --steering envs/sx-sim/steering-v1.npz \
  --prompt 'Raise the left gripper.' --seed 42 --output .cache/native/piper-steered.jsonl
```

The client checks the steering digest against the session. The server
checks the policy digest, three-camera layout and registered body ID.
For a control, start a plain server without steering and replace the
client's `--steering PATH` with `--native-views`. Omitting both options
selects the earlier YAM renderer. The same options work with
`scripts.eval.sx_transfer_suite`. Use separate output directories
and the same `--adapter`, scene, prompt, seed and horizon in both runs.

#### Refit and probe

On the simulation host generate paired poses in a fresh directory.
A pose is kept only when both virtual arms can track the grasp frames.
The fit uses boxes. The held-out split uses cylinders and a different
random stream. Each body uses the same two generator seeds.

```bash
for v in bimanual-b601-dm bimanual-piper sentient-static-upper-body; do
  .venv-sx/bin/python -m scripts.eval.sx_pair_views pairs/fit --variant "$v" --seed 823411 --count 24
  .venv-sx/bin/python -m scripts.eval.sx_pair_views pairs/test --variant "$v" --seed 960502 --count 8 --test
done
```

Copy `pairs/fit` and `pairs/test` to the model host. Run from the same
revision on CUDA. Keep the activation cache with its input manifest.

```bash
.venv-policy/bin/python -m scripts.eval.sx_steer_fit pairs --checkpoint .cache/models/policy --rank 48
.venv-policy/bin/python -m scripts.eval.sx_steer_probe pairs --checkpoint .cache/models/policy
```

The fit writes `pairs/steering.npz` and a [receipt](../envs/sx-sim/steering-v1.json)
recording the split, hashes and visual errors. Use the same NPZ bytes on
both hosts. The probe writes individual scores and `pairs/metrics.json`.
It compares Ora's next-action distributions with the same brief assistant
reply, measured state and previous greedy YAM tokens. Each of the five
action slots is scored before sampling. KL is measured from YAM to
the candidate in nats at unit temperature. The prompt set covers lifting
a hand, opening and withdrawing, reaching and picking with either hand.

| Body | Visual MSE reduction | Native KL | Steered KL | Top token matches out of 40 |
| --- | ---: | ---: | ---: | ---: |
| B601-DM | 54.0% | 0.618 | 0.192 | 16 → 21 |
| PiPER | 52.4% | 0.978 | 0.287 | 13 → 21 |
| Static upper body | 60.4% | 1.055 | 0.388 | 12 → 23 |

An ablation on the same held-out pairs helps explain the choice of
steering map. Adding the mean training difference per robot reduced
visual MSE by only 2.3–5.3%. A mean per robot and camera reached
4.6–6.9%. Keeping a separate mean at each patch reached 39.0–41.9%.
The learned input-dependent term alone reached 44.2–56.4%. Combining
it with the fitted positional offsets gave the results in the table.
These ablations measure visual error only.

On the GB10, mean KL fell from 0.884 to 0.289 across 24 held-out poses.
23 poses improved. The most likely token agreed in 65/120 slots, up
from 41/120. Refeeding the YAM prefix on the first pose per body
preserved 15/15 top tokens with less than 0.002 nats divergence per slot.
These are conditional action comparisons. They do not measure physical
task completion or preservation of all language capabilities.

#### Action alignment during motion

We sampled two states from each of the 18 earlier YAM fixture recordings
at `1cd676b`, one at reset and one after 18 chunks (3 s). We rendered both
camera sets at the measured poses and used each original instruction.
The probe received a snapshot with a common text and action prefix,
without the original episode history. These scenes were excluded from
the visual fit. Their performance was already known from the earlier runs.

| Samples | Native KL | Steered KL | Top token matches | Poses closer |
| --- | ---: | ---: | ---: | ---: |
| Reset | 1.571 | 0.383 | 24 → 55 of 90 | 17/18 |
| After 3 s | 1.026 | 0.594 | 39 → 51 of 90 | 16/18 |
| Overall | 1.299 | 0.489 | 63 → 106 of 180 | 33/36 |

KL fell 48.9% on extraction, 63.8% on crossing and 70.6% on deposit.
The per-body reductions were 83.1% for B601-DM, 55.4% for PiPER
and 37.0% for static. The remaining gap is larger after motion.
The 36 poses are correlated. A closer distribution can still favor
a command that fails at the destination robot.

#### Matched extraction on the Spark

We reran the first scene of the earlier fixture series, seed 163485497,
with free reasoning and action decoding. The three conditions shared the
scene XML, instruction, initial grasp state, contact-v2 weights, sampling
seed and policy checkpoint. The earlier YAM run was at `1cd676b`.
A pass requires sustained bilateral contact on the requested hand more
than 50 mm above the start for the final 0.5 s, with no table strike
or disqualifying distractor motion.

| Input | B601-DM at 5 s | PiPER at 5 s | Static at 5 s | By 10 s |
| --- | --- | --- | --- | ---: |
| YAM reference | Miss | Miss | Miss | 2/3 |
| Native | Miss | Miss | Miss | Unmeasured |
| Native with steering | Pass | Miss | Pass | 3/3 |

The native B601 lifted 209 mm, then opened and dropped the plug. With
steering it was holding the object 176 mm up at the deadline. The static
upper body held it 227 mm up. PiPER had reached only 7 mm of held lift
by the deadline. At ten seconds PiPER had held above threshold for 4.41 s.
This is a repeated single scene and the native control ran only to five
seconds. It cannot establish a general success rate.

#### Fresh fixture seeds at `e4985f1`

We fixed the candidate before drawing a new starting seed and scored
each episode at the original deadline. The three fixture families and
object types were used previously. Neither the steering fit nor the
contact fit uses the evaluation scenes. Use the same arguments with
`--replay` for an offline audit of the recorded actions.

```bash
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite .cache/steered-fixtures \
  --unseen --seed 207514814 --require-wins 5 --model ws://127.0.0.1:18407 \
  --steering envs/sx-sim/steering-v1.npz --adapter envs/sx-sim/contact-v2.npz
```

The six-scene design needs at least five wins per robot. A second miss
on any robot makes that impossible. The suite completes the current
scene across all bodies, records the partial results and stops. The
first three scenes used seeds 207514814–207514816. The remaining
three were never scored.

| Body | Extraction | Crossing | Deposit | Completed trials |
| --- | --- | --- | --- | ---: |
| B601-DM | Pass | Miss | Miss | 1/3 |
| PiPER | Miss | Pass | Miss | 1/3 |
| Static upper body | Miss | Pass | Miss | 1/3 |

The partial cohort scored **3/9**, one pass per robot. No robot hit
the table or moved the distractor by 10 mm. This candidate cannot reach
the 80% target. The [machine-readable results](../envs/sx-sim/steering-v1-results.json)
separate visual and action alignment, the matched scene and fresh trials.

B601 lifted the spindle but ended 174 mm from the crossing goal.
On deposit it reached within 2 mm of the target. It was 15 mm from
center at the last held sample (8 s) and 38 mm away at 8.33 s. Its hand had yet to clear
the insert and the insert was moving. It earned zero settled samples.
The late release cannot satisfy the required 15 consecutive samples.
PiPER ended 4 mm from center still holding the insert. The static
upper body released and withdrew, but the insert settled 54 mm from
center, outside the 40 mm tolerance.

On PiPER the fully open 70 mm span corresponds to 0.263 on Ora's
95 mm scale. During extraction at chunk 8, the predicted left closure
ranged from 0.143 to 0.161. The separate contact adapter's pressure
assistance engaged, and the measured closure reached 0.564. Suppressing
pressure below the realizable closure threshold in an offline replay kept closure
at 0.263 at the first divergence. Later commands depend on the original
observations. A new closed-loop comparison is needed before changing
that controller. Visual steering alone leaves this interaction unresolved.

### Learned embodiment adapter

Use `--adapter envs/sx-sim/contact-v2.npz` with `scripts.eval.sx_native` for
a free instruction on any of the three calibrated robots. The option also
enables depth. Leave off `--depth-alignment`. The learned weights replace
the geometric estimate of the local grasp. The RGB observations, measured
anchors, native text and action interface, policy weights and decoder stay
the same.

The network estimates the chance of retention under load, finger contact
and table contact. All three robots share an 11 → 64 → 48 → 3 perceptron.
Its inputs are a two-axis offset in the jaw frame, grasp height, patch
width and height, two inclination components, squeeze and a three-way
embodiment code. Just before executing the first chunk the controller measures isolated surfaces in
overhead depth. It ranks candidate local poses under position, orientation
and squeeze errors, penalizes table contact and blends the strongest
candidates. During descent it applies rate-limited translation and rotation
corrections and remaps closure. Ora supplies the motion of both hands.
The adapter has no language input, task or object label, goal coordinates,
reward, fixture detector or access to scene body poses.

The projection assumes a calibrated horizontal work surface and initially
stationary, compact items. It can bias a deliberate off-center approach,
confuse a nearby object with the intended one or align to an old location
after an item moves. The strength of the correction matters. An assisted
episode measures the complete system. It cannot isolate Ora's unaided
performance or show that a learned mapping beats geometric alignment.

Partial closure gets extra assistance after seven consecutive 30 Hz
samples of centered overlap and a command over 0.08. The adapter can
increase a weak close command substantially. It can also affect a hand
intended to push or touch. Fully open and fully closed commands stay exact.

Version 2 adds a shared linear estimate of the 90th percentile of the
radius swept by released stock. After each successful probe both fingers
open. The simulator measures the furthest corner from the release axis
over the next 300 ms. A quantile regression on the same GPU uses only
width, height and body. There were 5,646 fitting and 1,146 validation
examples with a retained load. For validation stock, the estimated
radius covered the following fractions of observed releases.

| Body | Estimated radius | Observed 90th percentile | Coverage |
| --- | ---: | ---: | ---: |
| B601-DM | 70.5 mm | 66.9 mm | 93.1% |
| PiPER | 79.3 mm | 78.7 mm | 90.7% |
| Static upper body | 79.2 mm | 80.3 mm | 89.5% |

Near the work surface, a descending, partially closed hand uses the
estimated radius to avoid raised surfaces in the initial depth cloud.
The controller searches within 45 mm of Ora's proposed XY and penalizes
displacement. The proximity term excludes compact grasp candidates.
The estimated radius is a statistical guide. The controller has no
knowledge of whether the hand actually holds a load. It can move away
from an intentional edge or miss obstacles outside the initial view.

#### Rebuild the response model

Use the station environment above to generate independent physical probes
with a fresh output directory. Both hands squeeze randomized square stock
and undergo a 75 mm vertical load test. The labels use MuJoCo contacts and
lift sampled at 60 Hz. The final eight samples must all retain the load.
The training data contain no Ora rollout, natural-language demonstration
or task evaluation. The final 46 × 62 mm stock size is reserved for validation.

```bash
mkdir probes
for robot in bimanual-b601-dm bimanual-piper sentient-static-upper-body; do
  OPENBLAS_NUM_THREADS=1 .venv-sx/bin/python -m scripts.eval.sx_contact_data \
    "probes/$robot.npz" --variant "$robot" --count 512 --seed 42177
done
```

Copy the three numeric files and `scripts/eval/sx_train_contact.py` to the
Spark. In the CUDA environment run the following from their directory.

```bash
OMP_NUM_THREADS=2 nice -n 10 python sx_train_contact.py response.npz \
  bimanual-b601-dm.npz bimanual-piper.npz sentient-static-upper-body.npz
```

AdamW used seed 7181 and 100 epochs on the GB10. The 9,216 fitting probes
and 1,536 validation probes are balanced across bodies. The bundled
[training receipt](../envs/sx-sim/contact-v2.json) records the input and
weight hashes and all three output scores. Retention results on validation
stock follow. The prior always predicts each body's fitting-set retention
rate. Lower Brier score is better.

| Robot | Retention accuracy at 0.5 | Brier score | Prior Brier score |
| --- | ---: | ---: | ---: |
| B601-DM pair | 91.4% | 0.0588 | 0.2133 |
| AgileX PiPER pair | 92.4% | 0.0547 | 0.2412 |
| Static upper body | 94.1% | 0.0427 | 0.1566 |

#### Fixture evaluation

Serve frozen BF16 Ora on the Spark as above. Use a separate directory per
configuration and a fresh base seed for a new test. A rerun of these seeds
is a reproduction. The second command needs no GPU.

```bash
dir=.cache/fixtures
seed=163485497
weights=envs/sx-sim/contact-v2.npz
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite "$dir" --unseen --observe-chunks 60 --seed "$seed" --adapter "$weights"
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite "$dir" --unseen --observe-chunks 60 --seed "$seed" --adapter "$weights" --replay
```

Each robot gets two scenes per instruction, one per hand, with distinct
convex objects, random placement, yaw, dimensions, mass and a movable
yellow distractor. A robot-table strike or 10 mm of distractor movement
fails a trial. No outcome uses the model's stop token as proof of success.

| Request | Required outcome | Chunks |
| --- | --- | ---: |
| Extract from a frame | Hold the object unsupported more than 50 mm above rest with both fingers of the specified hand for the last half second. | 30 |
| Carry over a barrier | Cross the barrier and reach within 60 mm horizontally of the marker, with bilateral contact above 50 mm at every 30 Hz sample from the source through arrival. | 38 |
| Deposit in a tray | Carry from the source to the tray under the same contact and height requirements. Release within 40 mm, settle and withdraw both grippers at least 100 mm for the last 15 samples. | 50 |

A score above 80% on each body requires at least five successes out of
six on each. This small test covers single-hand manipulation with both arms
available. Novelty is relative to adapter fitting. Ora's pretraining may
include similar tasks or objects.

The optional 60-chunk observation runs for up to ten simulated seconds.
The main score uses the original 30, 38 or 50 chunks. A separate replay
of the full recording produces the `extended` entry. The two observations
share one trajectory and must never be counted as independent trials.
The manifest binds the source, weights, scene and time budgets.

#### Frozen evaluations

The first attempt at `6943943` stopped at 4/7 when a second B601 miss
made the target unreachable. It used seeds 176735461–176735463. All
three crossed the barrier, the static upper body extracted the plug and
B601 missed the deposit. The next run used the same contact network
with sustained-overlap pressure assistance at `b2d00cd`. On seeds
159140930–159140935 the B601 pair passed 2/6, PiPER 3/6 and the static
upper body 3/6. Extraction scored 1/6, crossing 5/6 and deposit 2/6.
For these earlier versions use `contact-v1.npz` at the matching commit
and omit `--observe-chunks`. Replaying an earlier cohort requires that
exact source. New seeds change the scene and policy sampling together.
Differences between cohorts cannot establish an improvement due to the
adapter alone.

At `1cd676b` the v2 weights ran on fresh seeds 163485497–163485502.
The task families and object types repeat from the previous cohort.
The dimensions, poses, masses and sampling seeds are new. The adapter
trained on separate gauge probes. Earlier fixture failures informed
the design, so this is a repeated benchmark with fresh instances.

| Body | Original deadline | Through 10 s or model termination |
| --- | ---: | ---: |
| B601-DM | 2/6 | 4/6 |
| PiPER | 2/6 | 2/6 |
| Static upper body | 3/6 | 4/6 |
| Overall | 7/18 | 10/18 |

No body reached 5/6. Extraction scored 2/6, barrier crossing 4/6 and
deposit 1/6 at the original deadlines. With more time the respective
counts were 4/6, 4/6 and 2/6. The B601 insert ended 4.3 mm from the tray
center but had settled for only seven samples at the deadline. At model
termination it had settled for 32. Seven of the eight remaining failures
had finger contact but never reached 50 mm of bilateral unsupported lift. The eighth ended 64 mm from the tray center.
There were no observed robot-table strikes or distractor disqualifications.

Replaying the same recorded action chunks with the learned radius removed
changed measured motion in eight episodes. This diagnostic produced 6/18
at the deadline and 8/18 with the extension. After the first difference,
the recorded commands no longer correspond to the new observations. This
is an offline sensitivity check. Closed-loop evaluation requires fresh actions.

### Evaluate held-out instructions

The commands below illustrate an assisted run with known seeds. Use a
new directory and a fresh base seed after any tuning. Omit `--depth-alignment`
on both commands to test the default transfer. Serve the
unmodified BF16 model as above. The eight consecutive seeds control both
episode sampling and scene generation. Every robot sees every scene. The
first launch locks the exact source digests, checkpoint, scenes, instructions
and horizons in `manifest.json`. Resume with the same command. Completed logs
are replayed. Archive a truncated log separately before repeating only that
episode.

```bash
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite .cache/transfer --seed 12790280 --depth-alignment
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite .cache/transfer --seed 12790280 --depth-alignment --replay
```

The second command needs no GPU inference. Use the same simulator, registry
and code for replay. It verifies every chunk's anchor, measured end state
and native coordinates, checks contacts at 600 Hz and saves 30 Hz traces.
Neither the model's done token nor reaching the chunk budget establishes
success. All tasks fail on any robot-table contact or if the other object's
center moves 10 mm or more.

| Request | Required physical outcome | Budget |
| --- | --- | ---: |
| Touch gently | Requested fingers touch the object and its center stays within 30 mm of its starting position throughout. | 18 chunks |
| Lift and hold | The named hand maintains bilateral contact more than 50 mm above rest, unsupported for the last 0.5 s. | 26 chunks |
| Carry over the circle | During a bilateral unsupported lift above 50 mm, the object's center passes over the 65 mm radius circle. Release is outside this instruction. | 34 chunks |
| Hover | No robot contact with the object during the episode. For the last ten samples the requested grasp point stays within 40 mm of the point 100 mm above the center of its top surface. | 18 chunks |
| Place and release | The requested hand lifts with bilateral contact above 50 mm. The object ends supported within 40 mm of the circle center, free of the robot, with both hands at least 100 mm away and speed below 20 mm/s and spin below 0.3 rad/s for 15 samples. | 46 chunks |

Each of the first three requests has a left and right trial. The hover
and place instructions add two new outcomes, one trial each per body.
Pose, yaw, size and mass vary with the seed. A yellow distractor sits on
the opposite side. Prompts name the hand and color, so the trials cannot
isolate object selection by language. Nothing here establishes that a
task or object was absent from Ora's pretraining.

### Frozen Spark runs

The server used the released BF16 checkpoint with SHA-256
`0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884`.
MuJoCo 3.11.0 ran locally. Every completed trial was scored by physics
replay. Use the corresponding commit to reproduce a historical manifest.

| Commit | Seeds | Inputs and objects | B601-DM | PiPER | Static |
| --- | --- | --- | ---: | ---: | ---: |
| `ed42a66` | 80224911–80224916 | Native RGB, depth assistance, spool, octagonal post, brick | 4/6 | 3/6 | 1/6 |
| `164add3` | 20596747–20596752 | YAM wrist fingers, wider correction, lidded can, hexagonal prism, carton | 3/6 | 1/6 | 3/6 |
| `ad34ad7` | 36567099–36567106 | YAM overhead and wrists, smoother correction, square-ended reel, bottle, beveled block, drum, packet | 3/8 | 3/8 | 3/8 |
| `7398d9b` | 12790280–12790287 | Bounded commands, same visuals and object families as the third run, depth alignment on | 5/8 | 4/8 | 3/8 |

These experiments change prompts, props, sampling seeds and the adapter
together. The differences in counts cannot measure the effect of a single
change. The three original outcomes and their budgets stayed fixed. The
third touch prompt explicitly asks for closing around the object. The
touch criterion still tests finger contact and bounded movement. It does
not establish a sustained grasp. A carry pass permits subsequent drops.

The first three rows are 60 scored trials on 20 distinct scenes. All ran with
local depth assistance. The first two cohorts scored 8/18 and 7/18. The
third scored 8/18 on those three tasks and 1/6 on the two additional tasks.

| Third cohort | B601-DM | PiPER | Static |
| --- | ---: | ---: | ---: |
| Gentle touch | 0/2 | 0/2 | 1/2 |
| Lift and hold | 1/2 | 1/2 | 1/2 |
| Carry over circle | 2/2 | 1/2 | 1/2 |
| Hover without contact | 0/1 | 0/1 | 0/1 |
| Place and release | 0/1 | 1/1 | 0/1 |

PiPER left the packet 10.3 mm from the goal and settled for 27 samples.
B601-DM and the upper body finished holding it. There were no overhead
fallbacks in 660 chunks. Depth assistance changed one requested pose by
83.3 mm. Replaying the same recorded absolute commands with just the
floor constraint yielded 6/24. That diagnostic omits policy feedback
after the states diverge. It cannot estimate closed-loop performance
without assistance.

### Follow-up checks at `7398d9b`

On seed 36567104 the upper body's left finger contacted the table during
a rapid change of elbow configuration. At 1.555 s the finger contacted
the table even though the numerical position residual was below 1 mm.
Limiting joints independently moved the problem to another recording.
Scaling the whole arm command change together removed both contacts in
the recorded-action replay. All 18 original core outcomes stayed unchanged.
The new client makes initial depth alignment optional because steering an
open hand toward an object can conflict with a free-space instruction.

After limiting the command step, a fresh Spark rollout with the same
bottle scene and sampling seed passed with a peak held lift of 99 mm,
a minimum horizontal goal error of 5.1 mm and no table contact.
The original failure remains in the third cohort. This retest and the
six hover comparisons below reuse the same scenes and do not count as
fresh trials.

On seed 36567105 every robot approached within 12 mm of the requested
hover point under both settings. None stayed there. The largest position
error in the final ten samples must be at most 40 mm.

| Robot | No depth alignment | With depth alignment |
| --- | ---: | ---: |
| B601-DM | 80.5 mm | 138.4 mm |
| PiPER | 101.2 mm | 108.4 mm |
| Static | 136.1 mm | 121.7 mm |

### Fresh seeds after the tracking change

The fourth cohort used the same prompts, object families, camera settings,
depth alignment and time budgets as the third. The poses, dimensions,
masses and sampling seeds were new. All 24 runs finished their budgets.
There were no overhead fallbacks across 660 chunks, no table contacts and
no distractor movements above the limit. The largest local correction
was 80.9 mm.

| Outcome | B601-DM | PiPER | Static | Total |
| --- | ---: | ---: | ---: | ---: |
| Gentle touch | 1/2 | 1/2 | 1/2 | 3/6 |
| Lift and hold | 1/2 | 1/2 | 1/2 | 3/6 |
| Carry over circle | 2/2 | 2/2 | 1/2 | 5/6 |
| Hover without contact | 0/1 | 0/1 | 0/1 | 0/3 |
| Place and release | 1/1 | 0/1 | 0/1 | 1/3 |
| Total | 5/8 | 4/8 | 3/8 | 12/24 |

B601-DM left the packet 35.4 mm from center and clear for 69 stable
samples. PiPER missed contact. The upper body released 17.3 mm from
center but the hand ended only 27.7 mm from the object. The specified
withdrawal was 100 mm. No robot reached the 80% per-body target. The
same arm and object families recur, and each of the last two outcomes
has only one fresh seed per robot. These results do not establish
general task success or the performance of the depth-free default.

### Previous RGB-only results at `1bd4136`

The same BF16 checkpoint, instruction and scene seed 54 ran for 30 chunks
per robot. The table below reports measured cube motion over five seconds,
with zero task-specific policy weights. Replay verified the measured anchors,
poses and native joints from the recorded actions.

| Body | Peak lift | Final horizontal error | Robot touched table | Worst IK position residual | Worst tracking error |
| --- | ---: | ---: | --- | ---: | ---: |
| B601-DM | 120.4 mm | 8.9 mm | No | 0.10 mm | 15.3 mm |
| PiPER | 4.2 mm | 196.2 mm | No | 0.10 mm | 30.3 mm |
| Static upper body | 280.8 mm | 212.7 mm | Yes | 5.82 mm | 51.1 mm |

The IK residual measures the position error in the planned joint solution.
Tracking error compares each requested grasp point with the measured pose
after a 30 Hz control step. Contact and servo lag can affect the latter.
Both columns give the worst value across both hands.

None established a completed placement in that window. The B601-DM was
holding the cube near the target. PiPER did not lift it clear. The static
upper body lifted it after a table strike. The results separate a working
interface from task generalization. They say nothing about hardware safety.
Self-collision remains disabled and the servo parameters are nominal.

Extending the B601-DM run to 46 chunks reproduced the first 30 action
chunks exactly. The cube came to rest 13.8 mm from the center of the goal.
The strict B601 contact scorer still failed. At the last 30 Hz sample with
bilateral contact the cube was 12.9 mm above rest. Contact broke before a
held sample at or below 12 mm. This is one scene with an extended horizon.

The original paired cylinder check used seed 127 and seven chunks per scene. All
three bodies answered “Blue” on the right and “Red” on the left. The
nearer hand moved farther than the other hand and reduced its distance to
the cylinder in all six runs. No robot touched the table. Replay reproduced
all 42 action chunks' measured anchors, states and native joint positions.

| Body | Blue, right hand distance | Red, left hand distance |
| --- | ---: | ---: |
| B601-DM | 360.0 → 80.3 mm | 336.5 → 62.3 mm |
| PiPER | 360.0 → 110.9 mm | 336.5 → 67.3 mm |
| Static upper body | 360.0 → 157.3 mm | 336.5 → 71.5 mm |

Distances run from grasp point to cylinder center. These two layouts change
both side and color together. The test shows a change in approach direction
and reply with a fixed prompt. It does not establish contact, independent
color and side discrimination, or robustness to other scenes.

The fitted-head experiments later in this guide use different starting poses
and different action decoders. Their scores are specific to those experiments.

## Run the original reach suite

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
  the B601-DM and YAM grasp axes already agree. In the original reach suite the camera change
  preserves the starting joint positions, target locations and grasp centers.
  The open workspace uses the separate YAM home calibration above.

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
