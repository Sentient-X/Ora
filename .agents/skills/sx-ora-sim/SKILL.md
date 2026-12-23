---
name: sx-ora-sim
description: Run Ora on bimanual Sentient-X embodiments in headless MuJoCo, including BF16 inference on an ARM64 DGX Spark.
---

# Qualify a simulated Ora station

Follow [the setup and trial commands](../../../docs/sx-sim.md) from the root of this fork.
Keep the GPU server and station on loopback. The model host needs the Ora checkout and checkpoint
only. Keep the SX packages and meshes on the simulation host.

1. Check the exact registry checkout with `git -C "$SX/packages/sx-embodiments" rev-parse HEAD`.
   Verify both the local contract tests and the scripted negative controls with
   `.venv-sx/bin/python -m pytest -q ora/tests/playground`. The station and playground
   suite passed 16 tests using MuJoCo 3.11.0 and registry revision `cf1b082a`.
2. For a Spark, check `tailscale status`, then `ssh user@your-spark 'uname -m; nvidia-smi; free -h; df -h .'`.
   The tested host reported aarch64, NVIDIA GB10 and CUDA 13.0. Leave existing jobs running.
   Use the pinned BF16 policy without the drafter. Wait for `SIM_READY NVIDIA GB10` before starting
   the suite. The 18 GB weights remain cached between trials.
3. Check each station's `STATION_READY` name and port. Use one fresh output directory per body.
   Run the suite with seed 0 and compare the trial's `metrics.variant`, `metrics.embodiment_id`,
   `chunks`, `metrics.sim_s`, `metrics.distance_m` and `success`. Thirty chunks advance five
   seconds. Preserve failed trials. Stop after the bounded simulation and release the GPU.
4. Treat the scripted controller, policy reach result, throughput and physical qualification
   separately. Stop on mismatched body identity, missing meshes, invalid actions, stale captures
   or renderer failure. No hardware process belongs to this procedure.

| Symptom | Cause | Correction |
| --- | --- | --- |
| A visible robot consists of disconnected parts | MuJoCo's URDF import discarded visual geometry | Enable visual import before parsing. Hide collision geoms and keep their masks for the table. |
| Scoring moves with the seed but the disk stays invisible | The compiler folded an origin site into the world frame | Give the site a nonzero initial position. Check rendered RGB and the world site against the goal. |
| The model rejects the first episode | A fixed camera server forbids a camera override | Check the declared shapes locally. Send overrides only when the server advertises an image token budget. |
| SO-101 repeats one action for 25 of 30 chunks | The first Transformers experiment omitted the standard session's repeat guard | Reuse Ora's session and inspect the trial’s `applied_sampling` for changes to the effective action temperature. |
| The second robot appears to have the first robot's score | The suite resumes by task and seed | Give each station its own output directory and check the body ID in the result. |

## First bounded run

At seed 0 with policy seed 10000, scripted reaches on both bodies finished within 5 mm.
The BF16 run using Ora’s standard session missed the 35 mm hold threshold on both bodies.
B601-DM finished 54.3 mm away in 137.6 seconds of wall time and SO-101 finished 181.5 mm
away in 69.5 seconds. Each advanced five simulated seconds. Neither repeated consecutive
action token sequences. The earlier experimental session without the guard scored 12.7 mm
and 180.0 mm respectively. These single trials establish that the adapter runs the model.
They do not establish reliable reach performance or isolate the effect of the guard.

## Compare camera and grasp conventions

Use the [five-seed command](../../../docs/sx-sim.md#run-the-policy) on the B601-DM.
Keep the BF16 policy, seed offset, 30-chunk budget and 35 mm threshold fixed. Start
each station from its own revision and use separate output directories. Serve one trial
at a time on the Spark. Confirm the five results have the same body ID and five distinct
scene seeds, with policy seeds 10000 through 10004. Stop on a model error or missing
trial and inspect the station log before continuing. Keep every complete failure.

The camera and grasp checks run with `.venv-sx/bin/python -m pytest -q ora/tests/playground`
(19 passed). At the B601-DM start pose, YAM keyframe 0 with joint 1 set to −0.5 and
+0.5 rad on the left and right respectively, and both joint 4 values set to −1.1 rad,
matches the grasp axes to within 0.00001 per matrix entry. Keep the native registry
grasp point. Check the projection of each moving wrist’s own grasp at (294.23, 242.86)
pixels. Stop on a mismatch before running the model.

| Symptom | Cause | Correction |
| --- | --- | --- |
| The reference grasp appears rolled by 90° | A task scene declares different grasp axes from the state encoder | Load `STATION_MJCF` from `serving.sglang.omni_yam.kinematics` and compare at matched pan and pitch. |
| A wrist camera looks toward the hand but the finger scale is off | The provisional mounts used a 75° field of view and an estimated offset | Compose the encoder’s grasp-to-camera mount with the native tool-to-grasp transform. Check the 58° field of view. |
| A trial enters tolerance but scores a miss | The score counts the final three ticks | Check the final pose and consecutive hold count. A minimum distance alone cannot establish a pass. |

### Matched B601-DM run on GB10

On scene seeds 0–4, the original station at `1abd721` scored 0/5 with 194.1 mm mean
final error. The aligned station at `18ff30d` scored 0/5 with 77.8 mm mean final error.
All ten trials completed 30 chunks. Scripted controls on all five targets finished within
1.3 mm under each setup. Replaying the executed actions reproduced each final distance
and verdict. Count contacts on each 30 Hz tick by checking active MuJoCo contacts
(`efc_address >= 0`) between the table and left gripper bodies. All five aligned
replays registered contact, versus zero of the original five at this sampling rate.
This comparison is specific to the synthetic scene and five seeds.

## Adapt the static B601-DM reach policy

Use [the demonstration, fitting and serving commands](../../../docs/sx-sim.md#adapt-ora-to-the-b601-dm-reach-task).
The simulation host needs the matched SX packages and the policy host needs the pinned
BF16 checkpoint. The fitted NPZ is specific to the B601-DM registry ID and prompt.
Keep the unadapted policy available for comparisons.

1. Generate `demos.npz` with `python -m scripts.eval.sx_reach_demos` and a destination.
   The run produced 225 demonstrations and 1,800 chunks. Regeneration matched SHA-256
   `bacb95333561327ae7aabad40d79f691b0bf4ee5f72607700ff43c07aad93e37` in the tested environment.
   Move the file to the Spark. Fit once with `python -m scripts.eval.sx_reach`.
2. Serve through `python -m scripts.eval.serve_sx_sim --checkpoint PATH --reach-head FILE`.
   Wait for `SIM_READY`. The fitted head used for this run had SHA-256
   `0e1afb1003bd6cae569d4ea98136084a9a671cb2afae08cd877bb59889bdc920`.
   Verify the trial’s `reach_head_sha256` against your file. A refit on a different runtime
   can have a different digest. Stop on mismatched identity, failed demos or nonfinite actions.
3. Keep development and held-out seeds separate. The standard distribution varies each axis
   by 25 mm. Always include `sx_reach_wide` at 50–75 mm radius to test horizontal localization.
   Once a set informs a change, assign fresh seeds to the next held-out test.
4. The suite scores position only. For contact evidence, preserve each executed chunk and
   measured grasp pose. Replay with the next capture at chunk start. Compare the recorded
   positions at each boundary, then count active constraints with the tabletop on both arms
   at each physics step and final tick. Keep debug markers out of the model observations.

| Symptom | Cause | Correction |
| --- | --- | --- |
| A vertical-only policy passes a reach | A 35 mm tolerance contains most of the original disk offsets | Use the wide evaluation in addition to the original seeds. |
| The original BF16 session raises or lowers the arm past the target | Its requested heights miss even when the simulated arm tracks the command | Use the fitted translation head for the static task. Check commanded and achieved height separately. |
| The output does not follow a disk moved during a trial | The head embeds the scene once per episode | Reset after moving the disk. Exclude moving targets from this qualification. |

The first frozen head passed 20/20 standard trials on seeds 100–119 (mean 3.91 mm)
and 20/20 wide trials on seeds 300–319 (mean 4.19 mm). No table contact was detected
over the 120,000 replayed physics steps. The shortest final hold was 110 ticks.
Regenerating the 40 reset observations yielded 40 distinct JPEG triples, none identical
to the 225 training triples. This checks new disk locations within the training area.
It does not test new scenes, camera mounts, instructions or robot bodies.

## Pick and place with a free cube

Use [the pick-and-place commands](../../../docs/sx-sim.md#b601-dm-pick-and-place)
with the pinned B601-DM registry and three aligned cameras. The local simulation
and Spark can exchange NPZ archives over Tailscale. Keep the head separate
from the static reach head. The continuous trajectory evaluator does not use
the streaming server.

1. Run `.venv-sx/bin/python -m pytest -q ora/tests/playground/test_sx_pick.py`
   on the simulation host. Six tests passed, including an airborne release,
   a cube resting in the target without a lift and a table strike.
2. Run `scripts.eval.sx_pick_sim demos` on seeds 30000–30319, then
   `scripts.eval.sx_pick_policy embed` and `fit` on the Spark. The original
   320 demonstrations supplied 14,720 chunks and all passed the 600 Hz replay.
   Keep the input archives and embeddings. The training archive SHA-256 was
   `dcd626d5cb68dedc0bf9503d2163cd2cf87f89b8a36c1ba97268c811f85511cc`.
3. Capture evaluation images with `views` on the original render host.
   Check the four keys are images, states, prompt and embodiment_id. Keep
   development separate. Freeze the head before evaluating held-out scenes.
   Run `embed`, then `predict` on the Spark. Return the predicted paths
   and run `evaluate` on the simulator. Stop if prompt, registry, source
   digest, reset state or any JPEG differs. Never use teacher commands as a
   fallback for a failed trial.
4. Keep the action logs and trial metrics. Compare a second run with
   `--shuffle` on the same scenes. Inspect motion and collisions at the
   physics rate. Release the model process after inference.

| Symptom | Cause | Correction |
| --- | --- | --- |
| A collision surface extends across the open jaws | MuJoCo convexifies the complete rack and finger mesh together | For block contact use separate rack and pad boxes in the finger frame. Keep native meshes for rendering. |
| A dropped cube ends close to the target | Final XY alone loses the sequence of contacts | Require held lift at the start, continuous bilateral carry, held lowering and a settled, released object. |
| The wrong scene's motion occasionally passes | Randomized scenes can have similar cube and goal positions | Bind the predicted paths to the input archive, verify each regenerated observation and report all control trials. |

The Spark run used a four-component head with SHA-256
`114d879222cbb48991ed825a5b59887ceaded8312d54938449c887a07f4beed5`.
Development passed 32/32. The fixed head passed 40/40 on seeds 7000–7039
and 60/60 on 7040–7099. Shuffling the first group passed 2/40. Use new
seeds after any further tuning.

## Transfer the native policy across bodies

Use [the native simulation setup](../../../docs/sx-sim.md#use-native-ora-on-different-robot-bodies)
for new instructions and objects. Keep the camera mounts, grasp transforms,
jaw travel and home joint solutions fixed across scenes. The calibration
reference is the YAM station at `HOME_Q`. The earlier fitted-head scores
belong only to their original tasks.

1. Use registry `fc3ed20e` and matching SX contracts and geometry. Run
   `.venv-sx/bin/python -m pytest -q ora/tests/playground/test_sx_transfer.py`.
   The three cells must match both grasp sites and all three cameras at home.
   Swapping props must change the image while preserving the same free-space
   response to identical commands. The full playground suite with Torch passed
   43 tests on this checkout.
2. Serve the released BF16 checkpoint on the Spark without a head option.
   Check `SIM_READY`, forward the loopback port and keep one session active at a
   time. Stop on an incompatible action space, missing cameras or a changed
   checkpoint. Save an interrupted log separately and repeat only incomplete
   episodes in fresh sessions. End the server after the final inference.
3. Run a paired scene check. Change the cylinder side and color while leaving
   the question, instruction, sampling seed and body calibration unchanged.
   Compare the measured distance of each hand to the object separately from
   the answer. Keep object coordinates out of the action path.

```bash
mkdir -p .cache/native
for robot in bimanual-b601-dm bimanual-piper sentient-static-upper-body; do
  .venv-sx/bin/python -m scripts.eval.sx_native --variant "$robot" \
    --scene envs/sx-sim/objects.xml --seed 127 --chunks 7 \
    --prompt 'Reach toward the cylinder with the hand closest to it.' \
    --chat 'What color is the cylinder? Answer in one word.' \
    --output ".cache/native/$robot-blue.jsonl"
done
```

For the cube instruction in the guide, replaying all 90 chunks from seed 54
reproduced each recorded anchor, native joint vector and end-effector state.
B601-DM lifted 120 mm, PiPER lifted 4 mm and the upper body lifted 281 mm
with table contact. None completed a clean placement in five seconds.

| Symptom | Cause | Correction |
| --- | --- | --- |
| The static body matches the reference at home but misses predicted poses by 71 mm | The initial base placement puts the tabletop near a reach limit | Check a volume of both arms' poses. Lowering the simulated clamp 200 mm and resolving home brought the peak residual to 5.82 mm on seed 54. |
| Duplicate geometry names or invalid solid volumes during import | The static CAD contains repeated labels and thin surfaces | Remove redundant display names, import mesh shells and retain the URDF link inertias. |
| A color answer looks correct with no evidence of visual grounding | The movement instruction names the color | Remove both the color and the arm choice from the instruction. Swap the object with a distractor and compare the responses. |
| B601-DM finishes 13.8 mm from goal yet fails the strict check at 46 chunks | It lost bilateral contact after a held sample at 12.9 mm, before the 12 mm lowering requirement | Keep the failure. Inspect contact continuity and closure at release separately from final position. |

With seed 127 and the two cylinder layouts in the guide, all six trials
named the color and approached with the nearer hand. After seven chunks,
distances to the cylinder center ranged from 62.3 to 157.3 mm. Neither
the question nor the instruction supplied the color or side. Both attributes
changed together, so test them independently before claiming generalization.

## Frozen policy across three bodies

Run from the Ora fork. Use matching SX geometry, contracts and registry
`fc3ed20e`, MuJoCo 3.11.0, the BF16 server without a head, and the
`SIM_READY` loopback tunnel above. Confirm checkpoint SHA-256
`0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884`.
Stop before scoring if the checkpoint, scene digest, command shape,
recorded anchor, native coordinates or measured state disagree.

```bash
.venv-sx/bin/python -m pytest -q ora/tests/playground/test_sx_{transfer,cases,audit}.py
dir=.cache/sx/qualification
seed=12790280
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite "$dir" --seed "$seed" --depth-alignment
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite "$dir" --seed "$seed" --depth-alignment --replay
```

These are previously used seeds. For the next holdout, choose an unused
base before inference and keep the eight consecutive seeds, horizons,
scene generator and criteria fixed across robots. The manifest locks
the scene and controller inputs. Keep every outcome. Use the matching
commit for historical replays. Replay overwrites derived traces and
results, so use a copy. For a direct transfer with table clearance alone,
omit `--depth-alignment` from both commands and use a new directory.
The native client also accepts this option. The policy always gets RGB,
measured grasp state and the free instruction. Rendering a virtual YAM
requires simulation geometry. It can expose surfaces behind the native
body. Never use these scores as evidence of physical camera or arm safety.

At `7398d9b`, 71 playground tests passed with Torch installed.
The first two assisted cohorts passed 8/18 and 7/18. At `ad34ad7` the
assisted run passed 9/24, three per body, over seeds 36567099–36567106.
Across 660 chunks the virtual overhead renderer never fell back to the
native image. The largest depth correction was 83.3 mm. Separate a
recorded-command replay from a closed-loop retest. With the camera feed
no longer updating the policy, replay cannot measure how the policy
would have reacted to changed motion.

| Observation | Cause | What to do |
| --- | --- | --- |
| The hand center is within 12 mm but there is no contact | An open jaw pair can straddle the target | Read actual MuJoCo finger contacts. Never score a reach as a touch or bilateral grasp. |
| The hand moves sideways when the wrist tilts past 45° | A sharp threshold dropped the entire correction | Use acquisition and release thresholds and a 7.5 mm per row change limit. Test increasing tilt and closure across successive rows. |
| The upper body hits the table even with a submillimeter IK residual | On seed 36567104 a joint target changed about 0.47 rad in 33 ms. Independent joint clips distorted the trajectory on another recording. | Limit the arm vector together, including across chunks. Replay and rerun with the frozen policy. The repeat achieved 99 mm lift, 5.1 mm closest horizontal error and no table contact. Keep the original miss. |
| A hover looks correct briefly | The policy continues descending | Check the entire final ten samples. All six paired runs on seed 36567105 approached within 12 mm, yet no run held within 40 mm, with or without centering. |
| The websocket closes mid-trial | The Spark rebooted during the first hover chunk | Verify the peer with `tailscale ping`, check listener and server PID, restore the same checkpoint and tunnel, archive only the partial JSONL and resume the same manifest. All 18 complete logs replayed before the interrupted episode ran again. |

Stop the owned server after the last inference. Check for table contact
at 600 Hz and sustained held or settled intervals. Keep all failures in
the denominator, including episodes that reached the time limit.

With the command bound and depth alignment active, the fresh run at
`7398d9b` scored 12/24 on seeds 12790280–12790287. B601-DM passed 5/8,
PiPER 4/8 and the upper body 3/8. No robot hit the table. All three
missed the sustained hover. Carry was strongest at 5/6. Only B601-DM
completed placement and withdrawal. The static hand finished 27.7 mm
from the packet, short of the required 100 mm clearance.

The laptop tunnel dropped twice during the bottle carry. A surviving
loopback server can be reused after checking its PID, port and checkpoint.
Keep the archive of each attempt distinct. The second interruption was
a WebSocket heartbeat timeout. The evidence bundle's `transport.py`
launches the same entry point with `ping_timeout=300`, matching the
existing message deadline. It resumed all 15 completed logs. The
heartbeat change leaves the conditions and model outputs unmodified by
the transport layer.

For a deterministic replay check, hash the original results and traces
before using the replay command above. With the 24 final episodes and
seven controls, both results files and all 31 traces matched byte for
byte on the same simulator.

```bash
shasum -a 256 "$dir/results.json" "$dir"/*.trace.json > "$dir/before.sha256"
.venv-sx/bin/python -m scripts.eval.sx_transfer_suite "$dir" --seed "$seed" --depth-alignment --replay
shasum -a 256 -c "$dir/before.sha256"
```

## Learn local contact response with frozen Ora

Use the [probe, Spark training and fixture commands](../../../docs/sx-sim.md#learned-embodiment-adapter)
with MuJoCo 3.11.0, SX at `48886234` and embodiments at `fc3ed20e`.
Check the three body identities and run
`.venv-sx/bin/python -m pytest -q ora/tests/playground/test_sx_{contact,unseen}.py`.
The scripted controls only establish that the physical tasks are feasible.

1. Collect 512 probes per size and robot with seed 42177. Check all seven
   groups in each log. Send only the numeric probes and trainer to the GB10.
   The Spark run printed `epoch 100 loss 0.054309483617544174` for the final
   minibatch and reported 9,216 fitting rows and 1,536 validation rows.
   Check `shasum -a 256 envs/sx-sim/contact-v2.npz` against the JSON receipt.
2. Run the full policy without a fitted action head. Supply the weights to
   the MuJoCo station with `--adapter`. Keep task text, item position, target,
   episode score and scene state out of the learned response. Stop on a
   changed source, body, weight or scene hash. Preserve all misses. Never
   pool partial cohorts, scripted tests or calibration probes into a score.
3. Lock a fresh six-scene suite for each new candidate. Use the matching
   checkout, adapter and seed with `--unseen --replay` to verify a complete
   cohort. Each robot needs at least 5/6. A second miss on any one robot
   makes the gate unattainable for that candidate.

| Failure | Cause | Fix or stop condition |
| --- | --- | --- |
| Integer pose test raised a NumPy casting error | Normalizing a copied integer axis in place | Convert the axis to float before division and check a proper orthonormal rotation. |
| High retention accuracy but no lift | In scene 176735461 B601-DM touched the plug without lifting. PiPER stayed open. Probe accuracy conditions on a proposed contact and squeeze. | Inspect actual closure, command and local overlap. Count only audited physical outcomes. |
| Grip assist touched a hover object in a development replay | A single nearby command could trigger loaded squeeze during a descent. | Check for sustained centered overlap and test release. Seven consecutive rows prevented contact in all three recorded hover approaches on 12790286. This did not establish hover success. |

Use the v2 trainer and probe generator together at `1cd676b`. The earlier
probe files omit the release radius. With the same sizes and RNG seed the
10,752 original feature and contact rows were identical. Check
`response.json` for 1,784 + 1,637 + 2,225 retained training rows. On the
separate size group the 90th-percentile model covered 93.1%, 90.7% and 89.5%
of measured radii. These figures say nothing about policy completion.

The first full suite at `b2d00cd` scored 8/18. All 18 traces and the scores
reproduced byte for byte. B601-DM carried the object to the tray on
159140932 but finished 69 mm from center. Local clearance is learned from
blind drops. Never use the goal marker as a controller input. For
`--observe-chunks 60` lock the seed and arguments on both commands. The
primary result comes from the deadline prefix. Only the nested `extended`
result and full trace use all available chunks. Keep late outcomes separate.

### Check the transfer gap before repeating the benchmark

At `1cd676b`, 99 playground tests passed. The frozen v2 run on
163485497–163485502 produced 7/18 at the original deadlines and 10/18
within ten seconds. Both full runs reproduced 19/19 files each with
`shasum -a 256 -c` on the results and traces. Seven of the eight remaining
misses failed to achieve 50 mm held lift. None hit the table. Stop and
diagnose the failed motion before sampling further seeds.

| Failure or question | Evidence | Action |
| --- | --- | --- |
| A placement missed by time alone | B601 on 163485499 had 7 settled samples at the deadline and 32 at model termination | Preserve both scores and use the prefix verdict at the original deadline. |
| PiPER failed on the left | Retention accuracy on 256 validation probes per side was 92.2% left and 92.6% right | Inspect the action history, including opening and lateral motion. The physical probes give no evidence for a left-only correction. |
| Does fresh overhead depth recover a disturbed object? | Re-registering isolated visible patches in 24 development recordings changed five position estimates. Both runs passed 14/24. | Keep this out of the controller. Test recovery under actual feedback before claiming a gain. |
| Does a clearance estimate change motion? | The archive's `ablate.py` replayed 18 logs without the fitted margin. Eight trajectories diverged. | Compare the first divergent chunk. After that point the recorded observations are stale. |

The evidence archive includes `side.py`, `ablate.py`, and the development
replay comparison. With the unpacked archive at `.cache/sx/learn`, run
`PYTHONPATH=. .venv-sx/bin/python .cache/sx/learn/side.py` and
`PYTHONPATH=. .venv-sx/bin/python .cache/sx/learn/ablate.py` from the Ora root.
The separate development comparison needs the previous round4 recordings
in `.cache/sx/adapt/round4`. Run `refresh.py round4 control` and
`refresh.py round4 refresh` with the same interpreter and import path.

## Steer the frozen visual stream on the Spark

Use [the paired-camera procedure](../../../docs/sx-sim.md#visual-activation-steering)
with the three SX registry IDs, the ABC measured-anchor interface and
checkpoint SHA starting `0e2b03e6`. The released NPZ starts with SHA
`02c803f6`. Keep port 18407 on loopback and use a Tailscale SSH forward.
The commands below use the Spark's existing environment. The station
uses `.venv-sx`. The GPU host needs no SX meshes.

1. For a refit, use `scripts.eval.sx_pair_views` to generate 24 boxes per
   body at seed 823411 and 8 held-out cylinder poses per body at 960502.
   Transfer only the paired files. Keep the splits separate before any
   solve. Run in a fresh root and never point the fitter at replay frames.
2. In the Spark checkout run the following commands for a fresh fit.
   Expect 72 training and 24 test files. Captured pairs have shape
   `(2, 3, 266, 4096)`. The published fit used rank 48. Its mean conditional
   action KL fell from 0.884 to 0.289 nats. The first-pose numerical
   controls preserved 15/15 top tokens on YAM refeed.

   ```bash
   .venv/bin/python -m scripts.eval.sx_steer_fit pairs --checkpoint models/policy --rank 48
   .venv/bin/python -m scripts.eval.sx_steer_probe pairs --checkpoint models/policy
   ```

3. Use `--steering envs/sx-sim/steering-v1.npz` on **both**
   `serve_sx_sim` and `sx_native` to use the released calibration.
   Check the JSONL header for native wrists, native overhead, the
   matching steering SHA and the expected contact SHA. For a control
   use a plain server and `--native-views` on the client. The normal
   client without either option renders YAM. Use the same contact
   adapter, seed, scene and prompt in all three arms of the comparison.
   Stop on a hash mismatch, incomplete log or changed camera layout.

| Observation | Cause | Action |
| --- | --- | --- |
| Some virtual overhead frames contain the target robot | A single YAM IK solve can fail to reach a distant pose. | Warm-start another solve on the same state and discard the pose if tracking still fails. Check the fallback counter before saving. |
| A constant offset barely changes visual error | Averaging across camera and patch removed spatial structure. One vector per body reduced MSE by 2–5%. | Keep the matched patch layout and input-dependent residual. The full map reduced MSE by 52–60%. |
| Action KL looks low with a shared prefix | Each comparison fixes the reasoning and previous YAM tokens. | Test free decoding in the closed loop, audit contacts at the deadline and count late recoveries separately. |

At `e4985f1` the combined playground suite with Torch and SX installed
passed 104 tests. On 163485497 the unsteered native and earlier YAM views
both scored 0/3 at 5 s. Steering scored 2/3, then 3/3 with 10 s allowed.
The first two fresh scenes each left at least one miss. The third made
five wins impossible on every body. The suite printed
`UNREACHABLE 5 of 6 bimanual-b601-dm bimanual-piper sentient-static-upper-body`.
Use the [fresh run command](../../../docs/sx-sim.md#fresh-fixture-seeds-at-e4985f1)
with the same `--require-wins 5` when replaying. The partial result is 3/9.
Never count the unused scenes or combine the matched comparison with that run.

| Failure | Cause or evidence | Action |
| --- | --- | --- |
| PiPER squeezed on a 0.143–0.161 command | The 0.08 pressure threshold can precede the physically open limit of 0.263. On 207514814, chunk 8 reached 0.564. | Inspect the command and measured aperture together. The archive's `aperture.py` reproduced 0.263 without the below-limit pressure on the first divergent chunk. Later replay commands are stale. |
| All three deposits failed despite passing close to the target | B601 released late, PiPER was still holding and the static item settled 54 mm off center. | Inspect unsupported bilateral lift, release time, final clearance and settled ticks. Keep the deadline and the 40 mm limit fixed. |
