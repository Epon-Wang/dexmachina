# brace_force

Object-level force reasoning for the BRACE gripper track: given the reference motion of an articulated
object (ARCTIC clips as shipped with DexMachina), compute the wrench its contacts must supply and check
whether a candidate set of gripper and environment contacts can supply it.

The package is independent of Genesis and of the rest of DexMachina (numpy, scipy, trimesh only); it
reads the object URDFs, meshes and processed sequences from `dexmachina/assets`. Nothing in
`dexmachina/` is modified. The one script that needs the simulator is the cross-check.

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
| `candidates.py` | 2F-85 pinch and push candidates on a part, pad patches, accessibility | 6.4 |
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

| Piece | Where |
|---|---|
| Simplified two-finger gripper (not the 2F-85 linkage) | `gripper_asset.py` → `dexmachina/assets/simple2f_hand/`, `dexmachina/envs/hand_cfgs/simple2f.py` |
| Force check of a gripper reference trajectory | `reference_check.py`, `scripts/stage2_reference_check.py` |
| Train / evaluate / record / repeat | `scripts/stage2_baseline.sh`, `stage2_eval.sh`, `stage2_video.sh`, `stage2_repeats.sh` |
| Learning curves, summary table | `scripts/stage2_curves.py`, `stage2_summarize.py` |
| Live online copy of an offline wandb run | `scripts/wandb_mirror.py` |

The thumb-index reference comes from DexMachina's own retargeting, run from `dexmachina/dexmachina/`:

```
python retargeting/parallel_retarget.py --clip laptop-0-653 --hand simple2f_hand --control_steps 2000 --save_name para --save -ow
```

Report: `brace_force/results/stage2/REPORT.md`.
