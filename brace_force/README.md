# brace_force

Object-level force reasoning for the BRACE gripper track: given the reference motion of an articulated
object (ARCTIC clips as shipped with DexMachina), compute the wrench its contacts must supply and check
whether a candidate set of gripper and environment contacts can supply it.

The package is independent of Genesis and of the rest of DexMachina (numpy, scipy, trimesh only); it
reads the object URDFs, meshes and processed sequences from `dexmachina/assets`. The force analysis
needs no simulator; the Stage 2 scripts and the cross-check do.

Changes to DexMachina itself are small: a hand cfg and asset folder for the gripper, a one-line fix in
`envs/robot.py` (wrist pose at reset), and an optional contact setting in `envs/base_env.py` (below).

## Layout

| Module | Content | Handoff section |
|---|---|---|
| `rigid.py` | required wrench of one rigid body (Newton–Euler), change of reference point | 6.2 |
| `kinematics.py` | pose trajectory → velocities and accelerations (smooth, then differentiate) | 6.2 "Numerics" |
| `urdf_params.py` | masses, CoMs, inertias, hinge from the URDFs; the hinge model the simulator really applies | 7.1 |
| `articulated.py` | two parts + hinge: per-part requirement, total wrench, lid moment about the hinge axis, joint-torque bounds | 6.2 |
| `contacts.py` | contacts, linearized friction cones, sliding contacts, grasp-matrix columns | 6.3, 6.4 |
| `allocation.py` | the four variants: EgoCPT-style least squares, feasibility LP, minimum required friction, robust vertices | 6.3 |
| `support.py` | the support surface as contacts with a contact mode (stick / slide / separate) | 6.4, 7.4 |
| `candidates.py` | pinch and push candidates of the UMI gripper on a part, pad patches, accessibility | 6.4 |
| `arctic_data.py` | processed ARCTIC sequences; the dataset statistics of Sections 7.2 and 7.3 | 7.2, 7.3 |
| `pipeline.py` | scenarios (strict / relaxed, with / without support), candidate-pair evaluation | 9, Stage 1 |

## Conventions

SI units. World frame, z up, gravity (0, 0, −9.81). A wrench is `[force; torque]`; every function states
the point its torque is taken about. A contact normal is the direction of the normal force on the
object. Quaternions are (w, x, y, z). `base` is the URDF link `bottom`, `lid` is `top`.

`brace_force/tests/` and `brace_force/results/` (reports, tables, figures, checkpoints) are kept local:
the repository's `.gitignore` excludes `*/tests/` and `*/results/`.

## Running

From the repository root, with the `dexmachina` conda environment:

```
python -m pytest -c brace_force/pytest.ini                 # tests (CPU, ~15 s)
python -m brace_force.scripts.run_stage1 --processes 16    # Stage 1 analysis of all sequences (CPU)
python -m brace_force.scripts.summarize_stage1             # tables.md from the results
python -m brace_force.scripts.plot_stage1                  # timeline.png per sequence
python -m brace_force.scripts.vo_controller_crosscheck --clip box-30-230   # needs Genesis
```

Results go to `brace_force/results/stage1/`; the report for Stages 0 and 1 is
`brace_force/results/stage1/REPORT.md`.

## Stage 2: gripper baseline inside DexMachina

The gripper is the UMI gripper, converted from the MuJoCo Menagerie model `umi_gripper` (MIT): two
fingers on one linear rail, no closed loop. Finger, finger-holder and camera meshes are unchanged; the
body is cut below the rail (no handle) and the two mirror mounts on top are removed, as it would sit on
a robot flange. The Stage 1 analysis uses its numbers (83.4 mm stroke, 80 N, a 25.8 x 40 mm pad at the
fingertip; `--pad-length 0.015 --pad-clearance 0.012` repeats it with the last 15 mm of the finger only).

| Piece | Where |
|---|---|
| Gripper asset and its retargeting config | `umi_asset.py` → `dexmachina/assets/umi_hand/`, `dexmachina/envs/hand_cfgs/umi.py` |
| Gripper reference from the human hand ("tiger's mouth": closes along the palm normal) | `hand_frame.py`, `wrist.py`, `scripts/handframe_reference.py` → `dexmachina/assets/retargeted/umi_hand/` (`*_vector_handframe.pt`) |
| Can a pinch hold an object in this simulator? | `scripts/pinch_hold_check.py` → `results/umi/pinch_hold.md` |
| Video of a gripper reference with the human hand joints | `scripts/reference_video.py --retarget-name <name>` |
| Force check of a gripper reference trajectory | `reference_check.py`, `scripts/stage2_reference_check.py` |
| Train; evaluate, repeat and record a finished run | `scripts/stage2_baseline.sh`; `stage2_postprocess.sh` (uses `stage2_eval.sh`, `stage2_repeats.sh`, `stage2_video.sh`) |
| Static-object reference, learning curves, summary table | `scripts/stage2_static_reference.py`, `stage2_curves.py`, `stage2_summarize.py` |
| Human demonstration next to a policy rollout, close camera | `scripts/stage2_policy_video.py`, then `stage2_compare_video.py --close-up` |
| Live online copy of an offline wandb run | `scripts/wandb_mirror.py` |

The asset is regenerated with `python -m brace_force.umi_asset --menagerie <mujoco_menagerie/umi_gripper>`,
the gripper reference with `python -m brace_force.scripts.handframe_reference`. The older two-vector
reference (`*_vector_para.pt`, thumb tip and index tip matched from the wrist with DexMachina's
`retargeting/parallel_retarget.py`) leaves the gripper's roll to the thumb tip's position and is no
longer trained on.

Contact setting. The simulator's contacts are soft constraints: an object held by friction alone creeps
at a speed proportional to its weight, whatever the grip force. With DexMachina's defaults a pinched
1 kg box leaves the UMI fingers in about 4 s. The UMI hand cfg therefore sets `contact_impedance: 0.99`,
which `base_env.post_scene_build_setup` applies to every geom of the scene (0.8 mm/s for the same box).
Hands without that key keep DexMachina's contacts; `UMI_CONTACT_IMPEDANCE=default` in the environment
trains the UMI gripper with them. `UMI_FINGER_OVERTRAVEL=0.04` lets the finger targets go 40 mm past
"closed", so that the grip force reaches the 80 N limit on thin parts too (off by default).

Report: `brace_force/results/stage2/REPORT.md`.

## Stage 3: gripper reference from the force analysis

The grasp comes from the Stage 1 analysis instead of the human hand: for a clip and a role (e.g. pinch on
the base + pinch on the lid), the candidate pair feasible on most frames (feasibility LP per frame), then
the pair and finger directions with the fewest collisions (gripper inside a part, the table or the other
gripper). Each gripper is fixed on its part and follows the demonstration's object trajectory. With
`--approach` it first follows the human hand (`hand_frame.py`) until that hand reaches the object, then
backs off, slides in and closes (`plan.with_approach`), so episodes start like the Stage 2 baseline's.

| Piece | Where |
|---|---|
| Contact candidates on the simulator's collision geometry (union of the convex pieces) | `pipeline.load_collision_meshes`, `scripts/run_stage1.py --geometry collision` |
| Gripper pose from a candidate, pair choice, collision screens, approach phase | `plan.py` |
| Reference in DexMachina's format (`*_vector_<name>.pt`, with the part each gripper holds) | `scripts/stage3_reference.py` |
| Imitation variants (default off): reference moved with its part; potential-based term | `--imi_object_frame`, `--imi_mode potential` (`dexmachina/envs/rewards.py`) |
| Replay a reference with physics and no policy | `scripts/stage3_openloop.py` |
| Did the policy establish the planned grasp? | `scripts/stage3_grasp_check.py` |

```
python -m brace_force.scripts.run_stage1 --geometry collision --objects mixer --out brace_force/results/stage1/collision
python -m brace_force.scripts.stage3_reference --clip mixer-30-230 --role pinch pinch --name bracea --approach
STAGE=stage3 EXP=s3aworld bash brace_force/scripts/stage2_baseline.sh mixer-30-230 <gpu> --retarget_name bracea
```

Report: `brace_force/results/stage3/REPORT.md`.
