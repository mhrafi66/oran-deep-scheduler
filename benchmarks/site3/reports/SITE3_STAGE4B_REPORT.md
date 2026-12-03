# Stage 4b: paired closed-loop X-C site adaptation, harness and one-seed smoke pair

**Run conditions.** Node `notch447`, Slurm job 17473747, 2026-11-25, 15:37–16:20 MST. Allocation remaining at close:
about 1h30m. No new Slurm submission and no long campaign. Stage 4a, the frozen trees, the checkpoints and the reserved
seeds are untouched.

**Convention.** Centralized simulation training is ONE shared model per architecture per run over all active cells. This
experiment is a one-site deployment intervention inside the seven-site, 21-cell world: only site 0 (cells 0–2) adapts,
using only its own three cells. The other six sites stay active under the identical starting X-C policy in both arms.

## 1. Design, pre-registered before any outcome

File: `site_bench/runs/s4b/MANIFEST_PREREGISTERED.json`, written at about 15:40, before the run.

| Item | Specification |
|---|---|
| Question | After a reproducible traffic shift, does updating X-C at site 0 from its own mature feedback improve timely delivery versus keeping the identical starting policy frozen? |
| Checkpoint | `cand_b0` 12-cohort pilot snapshot, file sha256 `fd2094f7…1a09`: actor, actor-Adam, world_ttis, version, duals, RNG |
| Source | X tree fingerprint `0a4f8f8c…cba04e` (asserted at startup) |
| Seeds | `cohort_seed = seed + 1009·index`, development indices **40, 41, 42** (fresh: 12–27 were used before). The reserved seeds 25790023/25791032/25792041/25793050 are a different family; the harness asserts no overlap |
| Shift | `arrival_probability` 0.35 → **0.60**, from cohort position 1 (index 41). This is a supported, event-seeded parameter: the same uniforms with a higher threshold give a coupled superset of arrivals, against an unchanged 8-TTI deadline. Protocol parameters are fixed per world, so the onset is at a cohort boundary |
| Windows | pre-shift = cohort 0; post-shift before activation = cohort 1; post-activation = cohort 2 (16 TTIs each, including the deadline/ACK drain) |
| Primary metric | site-0 timely fraction (timely / offered bytes, cells 0–2) in the post-activation window, adapting minus frozen |
| Decoder | collection AND evaluation both use the sampled X-C behaviour decoder with `policy_generator(cohort_seed, 'X', cell, tti)`, the same in both arms |
| Prices | fixed at the checkpoint's dual snapshot in both arms (no price updates) |

## 2. Harness (`site_bench/s4b/`)

* **`closed_loop.py`** runs one arm per process, each in its own world advanced by its own actions.
  * Per-cell actor routing: `site_actor` for cells 0–2, the unchanging `rest_actor` for the other 18 cells.
  * Site learner: `IndependentLearner('X')` with `temporal.active_cells = 3`, so credit reads only cells 0–2. It
    trains on trajectories filtered to cells 0–2 (asserted).
  * **The only difference between arms:** `adapt` copies an accepted update into `site_actor` at the clock's activation
    slot; `frozen` computes the identical update but never publishes it.
  * Every production guard stays enabled: the behaviour-likelihood check, the trust region and accept/rollback.
  * After every cohort it writes a resume checkpoint (`<out>/<arm>/resume.pt`: site/learner weights, Adam state,
    credit window, RNG, event log). Rerunning the same command continues from the next cohort.
* **Clocks:**
  * `--mode accelerated`: an accepted update becomes active at the first slot of the next cohort. The cohort close is
    when all first-ACK feedback has matured, so the effective update interval is **16 simulated slots**. Results are
    labelled **"accelerated adaptation"**.
  * `--mode deployment --delay-slots D`: publication happens at cohort close + D slots, first use at +1 slot. The
    scheduler keeps the old weights in the interim.
* **`deploy_clock.py`** holds the pure delayed-publication logic: collection, maturity, training start, publication
  and first eligible use. Samples are eligible only if generated under the learner's current version. Samples collected
  during training are discarded; in-flight samples are counted separately.
* **`analyze_pair.py`** runs the pairing checks, finds the first action divergence, and builds the per-window, per-cell
  and per-QoS metrics, with denominators and zero-offer flags.
* **`policy_shift.py`** measures v0 vs v1 on the 96 Stage 3f site observations.

**Matching across arms.** Layout and cohort seeds, event-seeded arrivals (`event_uniform(seed, 'traffic', c, u, t)`),
event-seeded per-UE channels, per-(cell, TTI) reseeded link-abstraction RNG, the per-(cohort, arch, cell, TTI) action
generator, the decoder, prices, and the initial learner/optimizer/credit/RNG state.

**Verified:** offered traffic is identical in all 21 cells in every window, including after the weights changed.

**Limitation.** Within a TTI, the number of link-abstraction draws depends on that TTI's transmissions. Diverged actions
therefore see different within-TTI draws, but the stream is reseeded per (cell, TTI), so the effect never leaks across
TTIs or cells.

## 3. Tests

Totals: **36/36 pass** across all suites, including the live boundary and freeze checks.

| Test | Result |
|---|---|
| `test_deploy_clock.py` | 4/4 |
| … short delay (4-slot batch, maturity 2, delay 5) | collect [0,4), mature 6, train 6, publish 11, first use 12; old policy until slot 11; the next batch only under v1 |
| … samples during training | discarded, never used; used + in-training + discarded = horizon |
| … measured cadence (16-slot batch, 39,400-slot delay) | **no activation in a 48-slot horizon**; with a 40,000-slot horizon, publish at 39,416 and first use at 39,417 |
| … zero delay | equals the accelerated cohort boundary (first use at slot 16) |
| `test_stage4b.py` | 5/5 |
| … identical start | identical initial actor sha in both arms |
| … no-publication control before activation | identical policy, decisions, service and update result in both windows |
| … exogenous matching | holds in all windows |
| … activation | only in the adapting arm, at slot 32, with the accepted update's sha |
| … deployment cadence | no activation inside the physical horizon |

## 4. Per-arm event timeline (accelerated adaptation; slots are 0.5 ms site TTIs)

| Slot | Adapting arm | Frozen arm |
|---:|---|---|
| 0 | collect cohort 0 under v0 (`34834b56…`), p = 0.35 | same |
| 16 | cohort 0 closed (feedback mature); learner fills the credit window (no update by design) | same |
| 16 | collect cohort 1 under v0, **shift onset p = 0.60** | same |
| 32 | cohort 1 closed; **update attempt: 2 PPO epochs, both accepted, v1 = `10c4794e…`**, 26.9 s (contended) | identical update, identical v1 sha; **computed, not published** |
| 32 | **activate v1 at site 0: first scheduler use at slot 32** (sample age 0–16 slots: data from slots 16–31) | stays at v0 |
| 32–47 | collect cohort 2 under v1 | collect cohort 2 under v0 |
| 48 | cohort 2 closed; update attempt on v1-generated data: **accepted, v2 = `b731362a…`** (published; no later window) | update attempt on v0-generated data with the learner at the unpublished v1: **rejected by the production behaviour guard** ("Reference does not reproduce generating likelihood"). This is the correct outcome |

**Behaviour-policy validity.** Every accepted update trained on data generated by exactly the version the learner held.
The guard enforced this in the frozen arm.

**Deployment cadence.** No deployment-cadence physical run reached activation. With the measured 19.7 s contended update
time, publication would come about 39,400 slots after collection, far beyond this 48-slot run. In that mode the adapting
arm schedules exactly like the frozen arm throughout (clock test and `pair_analysis.deployment_cadence`), so no separate
deployment-mode physical run was spent.

## 5. Metrics (site 0 = cells 0–2; bytes; denominators shown)

| Window | Arm | Site policy | Offered | Timely | Deadline-failed | Timely fraction | Cell 0 (offered / timely) | Cell 1 | Cell 2 | 21-cell world timely / offered |
|---|---|---|---:|---:|---:|---:|---|---|---|---|
| pre-shift (p 0.35) | adapt | v0 | 44,288 | 2,944 | 41,344 | 6.65 % | 15,104 / 896 | 12,928 / 768 | 16,256 / 1,280 | 18,560 / 298,240 |
| | frozen | v0 | 44,288 | 2,944 | 41,344 | 6.65 % | identical | identical | identical | identical |
| post-shift, before activation (p 0.60) | adapt | v0 | 59,776 | 2,944 | 56,832 | 4.93 % | 20,736 / 640 | 18,304 / 640 | 20,736 / 1,664 | 20,864 / 430,208 |
| | frozen | v0 | identical | | | | | | | |
| **post-activation** (p 0.60) | **adapt** | **v1** | 62,976 | 2,944 | 60,032 | **4.67 %** | 21,376 / 768 | 21,120 / 1,024 | 20,480 / 1,152 | 19,840 / 431,232 |
| | **frozen** | v0 | 62,976 | 2,944 | 60,032 | **4.67 %** | identical | identical | identical | identical |

**Post-activation, per QoS class** (both arms identical; no class lacks offered traffic):

| QoS class | Offered | Timely | Timely fraction |
|---|---:|---:|---:|
| 0 | 22,016 | 2,304 | 10.5 % |
| 1 | 19,584 | 512 | 2.6 % |
| 2 | 21,376 | 128 | 0.6 % |

**Paired difference (adapt − frozen), post-activation:**

* site timely bytes **0**; deadline-failed bytes **0**; timely fraction **0.0**;
* per QoS class 0 / 0 / 0; 21-cell world 0.

**First action divergence: none.** All 48 site decisions in cohort 2 are identical across arms, even though the adapting
arm demonstrably scheduled with v1.

**Why** (`policy_shift_v0_v1.json`, 96 Stage 3f site observations):

| Quantity | Value |
|---|---|
| Largest per-component log-probability change, v0 → v1 | 0.0082 |
| Mean (over observations) of the per-observation maximum | 0.0021 |
| Greedy allocations that change | 41/96 (argmax flips near ties) |
| **Sampled allocations that change** (same uniforms, as in the experiment) | **2/96 (about 2 %)** |

At about 2 % per decision, a 48-decision window is expected to show about 1 flip; it showed 0.

**Descriptive outcome of this one-seed smoke pair:** no gain and no loss. **No claim about adaptation is made.**

**Two kinds of deadline miss, kept apart:**

* **Packet deadline misses in simulated radio time** are the "deadline-failed" bytes above (radio-time deadline of
  8 TTIs).
* **Scheduler compute-deadline misses** come from Stage 4a: the best exact site scheduler takes 114.9 ms (X-C) per
  0.5 ms slot, so 160/160 slots miss in wall-clock time. The accelerated simulation assumes grants are on time.

## 6. What the next pilot needs (consequences of this smoke pair, not results)

1. **More post-activation exposure and more updates.** One trust-region PPO step changes about 2 % of sampled decisions,
   so several successive accepted updates and many post-activation slots per seed are needed before service can
   differ.
2. **An evaluation decoder decided up front.** Either keep sampled decoding with matched uniforms (the current design,
   the least variance-inflating), or add a separate greedy evaluation pass applied identically to both arms. Greedy is
   41/96 sensitive, so it is a different estimand and must be pre-registered.
3. **Paired independent seeds** with uncertainty on the paired differences (for example, a paired bootstrap over
   seeds).

**Estimated cost of a meaningful paired pilot** (accelerated mode, 18 PRB, from the measured 17.2–17.5 s per world TTI
alone, about 4.7 min per 16-TTI cohort):

* Per seed: 2 shared pre-activation cohorts (identical across arms, so computable once) plus 6 post-activation cohorts
  per arm = 14 arm-cohorts ≈ 66 min of GPU time.
* **10 paired seeds ≈ 11 GPU-hours** on one RTX 6000 Ada, or about 6 h of wall time on 2 GPUs.
* Running two arms on one GPU in parallel gave about 10.3 min per cohort pair, which is no better than sequential.

This would need a new Slurm submission (not done here).

## 7. Commands

```bash
cd ~/ORAN_Site3_Deployment_Benchmark
./site_bench/s4b/run_pair.sh            # accelerated smoke pair (both arms, resumable per cohort; ~31 min on one GPU)
python3 site_bench/s4b/analyze_pair.py site_bench/runs/s4b/accel
PY=~/miniconda3/envs/oran_scheduler/bin/python
$PY site_bench/s4b/policy_shift.py $SP/site3_fixture/actor_obs.pt site_bench/runs/s4b/accel/adapt/resume.pt ~/oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/cand_b0/checkpoint.pt
# next pilot, one seed (more cohorts = more post-activation updates); repeat per fresh index triple (+ more indices):
$PY site_bench/s4b/closed_loop.py --arm adapt  --mode accelerated --out site_bench/runs/s4b/pilot_s1 --indices 50,51,52,53,54,55,56,57 --p-pre 0.35 --p-post 0.60 --shift-at 1
$PY site_bench/s4b/closed_loop.py --arm frozen --mode accelerated --out site_bench/runs/s4b/pilot_s1 --indices 50,51,52,53,54,55,56,57 --p-pre 0.35 --p-post 0.60 --shift-at 1
# deployment cadence (no activation expected within short runs):
$PY site_bench/s4b/closed_loop.py --arm adapt --mode deployment --delay-slots 39400 --out site_bench/runs/s4b/deploy ...
```

## 8. Fingerprints

* File sha256 of every script: `site_bench/s4b/SHA256SUMS`.
* Source trees unchanged: X `0a4f8f8c…`, RWT `2c0f46ea…`, S `63e525c0…`.
* Checkpoint `fd2094f7…1a09`.
* Weights in this run: v0 `34834b56…`, v1 `10c4794e…`, v2 `b731362a…`.

## Open work (unchanged and visible)

* Grant path: batching RBGs within the freeze (not exact; needs a quantified variant).
* Plan index offset for sites other than site 0.
* Vectorized teacher-forced X replay in the learner.
* Local-learning redesigns for R, T, W, X-A (21-cell critic and advantage) and S (counterfactual labels).
* The meaningful paired adaptation pilot above, then 273-PRB runs and reserved-seed final validation.
