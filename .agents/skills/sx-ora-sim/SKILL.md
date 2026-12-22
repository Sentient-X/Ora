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
