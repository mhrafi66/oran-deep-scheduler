# Stage 6: isolated three-cell compute benchmark (3 cells × 40 UEs, 16 site slots = 48 cell decisions)

**Run conditions.** 2026-11-28, notch447, Slurm job 17546513, one RTX 6000 Ada (4 cores). No architecture or
learning-objective change.

**Setup.**

* Each architecture's **existing, validated training routine and saved checkpoint** were used.
* Only the cell-count configuration keys were changed.
* Where configuration validation refuses 3 × 40, the routine's own components were called directly. That single
  validation check is the only thing bypassed (in-process, no source edit), and it is reported below.

**What "isolated" means.** A 3-active-cell world: the other 18 cells are silent, not interferers. Results are labelled
**"isolated three-cell compute benchmark"**.

**Timers.** CUDA-synchronised wall time. Pure learner time is reported separately from Sionna collection, teacher-label
generation and simulated branch generation.

## 1. Cell-count configuration keys and what the validators do

| Arch | Routine / tree | Config keys set | Validator verdict at 3 cells × 40 UEs | Exact location | Smallest change to run by config |
|---|---|---|---|---|---|
| R, T, W | RWT pilot (`rwt/runtime.Pilot`, `RWTLearner`), `~/ORAN_RWT_Teacher_Optimization`, long-run configs `configs/rwt/fullscale/{r,t,w}_15cells_40ue_18prb_512cohorts.json` | `temporal.active_cells` 15 → **3** (`users` 40 already) | **REJECTED:** "Extended protocol must have 15/18 active cells, 40 UEs, 18 PRBs and 16-TTI closed episodes" | `src/oran_scheduler/rl/portfolio/rwt/runtime.py`, `validate()`: scale schema `p.active_cells not in (15,18)`; pilot schema `p.active_cells>3 or p.users>16` | allow `active_cells == 3` (with `users == 40`) in the scale-schema check. `RWTLearner` itself does not validate |
| X-A, X-C | integrated temporal driver (`scripts/run_phase4_integrated.py`: `IndependentLearner` + `collect_temporal`), frozen X tree, `configs/temporal/X_native.json` / `X_credit.json` | `active_cells` and `temporal.active_cells` 2 → **3**, `temporal.users` 12 → **40** | **REJECTED:** "Temporal acceptance bound exceeded" (acceptance mode: `users > 16`); full-scale mode is refused by the driver ("NOT AUTHORIZED") | `src/oran_scheduler/rl/portfolio/campaign_contract.py`, `validate_config`: `p.total>32 or p.active_cells>3 or p.users>16` | raise the acceptance `users` bound to 40 (3 cells is already allowed) |
| X-C (additionally) | as above | — | after a strict full-state load, the first update **crashes**: `IndexError: index 2 is out of bounds for dimension 1 with size 2` | `x_credit.py:91` (`_batch`, `baseline[t, c]`): the checkpoint's `x_credit_window.history` is 5 × [16, **2**], saved at the pilot's 2 cells | reset the credit window on a cell-count change, so the first cohort refills it (the native "no baseline yet" path) |
| S | validated D3/R1 world-Q/MPO learner (`s_d3/cohort.run_cohort`, `D3PhysicalLearner`), `~/ORAN_S_Training_Optimization`, `configs/s_learnability/d3b_r1_pilot.json`, recommended bitwise mode `ORAN_S_CRITIC_IMPL=graph ORAN_S_NOGRAD_REUSE=1` | `temporal.active_cells` 2 → **3**, `temporal.users` 12 → **40** | **REJECTED:** "Pilot geometry/PHY settings must equal the authoritative six-hour values; no silent change" | `src/oran_scheduler/rl/portfolio/s_d3/contract.py`, `validate_d3_config`: `c['temporal'] != TEMPORAL` and `(active_cells, users, prbs, total) != (2,12,18,16)` (line 62); also `s_learnability/contract.py:21` | allow the 3 × 40 geometry in both contract checks |

## 2. Measured results: isolated three-cell compute benchmark (one 16-slot cohort, 48 cell decisions)

| Arch | Checkpoint (load) | Actor cells / records | Expensive part processed | Actor optimizer steps | Critic steps | **Pure learner (s)** | Learner stages (s) | Excluded: Sionna collection (s) | Excluded: teacher / branch generation (s) | Peak GPU |
|---|---|---|---|---|---|---:|---|---:|---|---:|
| **R** | `rwt-long-15cells …/r/segment-0/cohort_001.pt`, **loaded strictly** (actor, critic, all optimizers, version, replay RNG) | [0,1,2] / 48 | **critic: 21-cell frames** (18 silent); PPO: 48 records | 4 PPO epochs, **4/4 accepted** | 4 critic-fit epochs | **209.9** (+ imitation 4.6) | freeze 17.3, PPO 8.0, **critic fit 184.7** | 38.0 | teacher episode generation 69.1 (MU-PF labels, incl. Sionna) | 268 MiB |
| **T** | `…/t/segment-2/cohort_013.pt`, **loaded strictly** | [0,1,2] / 48 | critic: 21-cell frames; PPO: 48 records + subset selector | epoch 1 accepted, **epoch 2 rejected** by the post-update KL/log-ratio guard (PPO stops) | 4 critic-fit epochs | **198.8** (+ imitation 7.6) | freeze 15.8, PPO 12.9, **critic fit 170.1** | 38.1 | teacher episode 70.2 | 269 MiB |
| **W** | `…/w/segment-1/cohort_012.pt`, **loaded strictly** | [0,1,2] / 48 | V-MPO on 48 records; critic: 21-cell frames | 4 V-MPO epochs, **4/4 accepted** (plus eta/alpha dual steps) | 4 critic-fit epochs | **45.6** (+ imitation 14.1) | **V-MPO 38.2**, critic fit 6.7, GAE / advantage batch < 0.01 | 39.1 | teacher episode 71.1 | **5.8 GB** |
| **X-A** | `snapshot_12cohort/train/ref_b0`, **full learner state loaded strictly** | [0,1,2] / 48 (362 genuine components) | critic: 21-cell frames; PPO: 48 records | 2 PPO, **2/2 accepted** | 2 critic-fit epochs | **193.3** | freeze 28.7, PPO 9.8, **critic fit 154.8** | 40.1 | — | 206 MiB |
| **X-C** | `snapshot_12cohort/train/cand_b0`, full state loaded strictly; **the 2-cell credit window was reset** (see §1) | [0,1,2] / 48 (388 genuine) | **credit and PPO: 3 cells only** (no critic) | cohort 1 fills the window (no update, by design); cohort 2: 2 PPO, **2/2 accepted** | none | **12.0** | PPO 9.6, diagnostic 2.4 | 40.2 + 38.8 (two cohorts) | — | 168 MiB |
| **S** | `oran-s-d3b-r1/…/checkpoint.pt`, **learner state loaded** (version 4); replay retains **64 transitions from the 2-cell/12-UE pilot** + 16 new | [0,1,2] / 48 new records; the world update replays **80 transitions** (only 16 three-cell) | **world-Q over 21-cell frames × the 21-cell joint allocation**; actor phase on genuine-choice anchors | teacher imitation 15 steps; world-MPO **8 updates × 2 epochs, all accepted**; prefix actor 9 steps | world-Q **128 fitted-Retrace regression steps**; prefix Q 32 steps | **889.1** | teacher fit 4.6, **world update 876.5**, prefix fit 8.0 | 51.3 | **matched-branch generation 1,549.4** (528 branch TTIs, Sionna) | 2.06 GB |

**Validated results reused.** X-C's site-local workload (48 records, 3-cell credit) was already measured in Stages
3f/4a at 11.6 s (original) and 10.15 s (exact prefetch), with 21-cell interferers active. The isolated run reproduces
that scale: 12.0 s. The other architectures had no matching validated three-cell measurement, so they were measured
here.

**3 or 21 cells?**

* PPO, V-MPO and the X-C credit processed only the **3 active cells' 48 records**.
* Every critic (R/T/W `FullPoolNetworkValue` and the X prefix critic) consumes a **21-cell `PublicWorldFrame`**
  (`NetworkRepresentation` loops over all `frame.cells`; the loss, duals and GAE are shaped [21, …]). In this world, 18
  of those cells are silent.
* **The critic fit dominates R, T and X-A** (155–185 s of 193–210 s) and **still encodes 21 cells**.

**Flags affecting comparison:**

* R/T use 4 PPO epochs plus 4 critic-fit epochs; X uses 2 + 2; W uses 4 V-MPO epochs plus 4 critic epochs.
* T's PPO stopped after epoch 1 (guard).
* Reference implementations were used for R/T/W/X-A. The bitwise or near-exact fast critic modes from earlier stages
  were not applied, except S (recommended bitwise mode).

## 3. S notes

* **Routine.** The native `run_cohort`, in the recommended bitwise mode (`ORAN_S_CRITIC_IMPL=graph
  ORAN_S_NOGRAD_REUSE=1`).
* **Branch step ran.** Cohort 4 is a branch cohort (`prefix.every_cohorts = 2`), so 33 matched slice branches were
  simulated (528 physical TTIs, 1,549 s of Sionna). This is simulator-only counterfactual generation: a live site cannot
  observe both branches.
* **Pure learner = 889.1 s,** about equal to the 857 s measured at 2 cells × 12 UEs. The world update replays a mixed
  buffer: 64 of the 80 transitions come from the 2-cell checkpoint. A clean three-cell figure would need a three-cell
  replay buffer, so this row is a compute benchmark of the native update, not of three-cell-only data.
* **Cell scope.** The world-Q is defined over the 21-cell frame and the joint allocation, so it is not 3-cell.

## 4. Summary: does configuration alone give a three-cell site learner?

| Arch | Config alone works? | Pure learner, 16 slots / 48 decisions (s) | Expensive part runs on | Excluded simulation / label time (s) |
|---|---|---:|---|---|
| R | **No** (`rwt/runtime.validate`) → after relaxing that one check: runs | **209.9** (+4.6 imitation) | 21-cell critic frames (critic fit 184.7) | collection 38.0; teacher episode 69.1 |
| T | **No** (same check) → runs | **198.8** (+7.6 imitation) | 21-cell critic frames (fit 170.1) | 38.1; teacher 70.2 |
| W | **No** (same check) → runs | **45.6** (+14.1 imitation) | V-MPO on 48 records (38.2); 21-cell critic frames (fit 6.7) | 39.1; teacher 71.1 |
| X-A | **No** (`campaign_contract.validate_config`: users ≤ 16) → runs | **193.3** | 21-cell critic frames (fit 154.8) | 40.1 |
| X-C | **No** (same check) **and** the saved 2-cell credit window crashes the first update (`x_credit.py:91`) → after a window reset: runs | **12.0** (matches the validated site-local 11.6 / 10.15) | 3 cells only | 79.0 (two cohorts) |
| S | **No** (`s_d3/contract.validate_d3_config`: fixed 2 × 12) → runs | **889.1** | 21-cell world-Q (world update 876.5); mixed replay | collection 51.3; **branch generation 1,549.4** |

**Answer.** None of the six runs from configuration alone. Each stops at a geometry validator; X-C additionally needs a
credit-window reset on a cell-count change. With only those checks relaxed in-process, every native routine runs on
3 cells × 40 UEs with its saved checkpoint, and every expected optimizer step executes.

**What this does and doesn't measure:**

* For R, T, X-A and S, the dominant computation (the critic, or world-Q) still processes **21-cell frames** with 18
  silent cells. These numbers are therefore **not** the cost of a true three-cell critic. That needs a learner that
  consumes 3-cell frames, i.e. a model change, left untouched here.
* S additionally depends on simulator-only branch labels.

## 5. Artifacts and commands

* Results: `site_bench/runs/s6/iso3_{R,T,W,XA,XC,S}.json`.
* Harnesses: `site_bench/s6/iso3_rwt.py`, `iso3_x.py`, `iso3_s.py`.

```bash
cd ~/ORAN_Site3_Deployment_Benchmark; PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8
for A in R T W; do $PY site_bench/s6/iso3_rwt.py --arch $A --out site_bench/runs/s6/iso3_$A.json; done
for V in XA XC; do $PY site_bench/s6/iso3_x.py --variant $V --out site_bench/runs/s6/iso3_$V.json; done
ORAN_S_CRITIC_IMPL=graph ORAN_S_NOGRAD_REUSE=1 $PY site_bench/s6/iso3_s.py site_bench/runs/s6/iso3_S.json   # ~42 min (branches)
```
