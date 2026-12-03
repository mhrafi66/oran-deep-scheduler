# Stage 4c: verified audit + pilot-protocol paired run, development seed 70 (accelerated adaptation)

**Run conditions.** 2026-11-28 on notch447, Slurm job **17546513**. The Nov 25 job 17473747 is historical. The run
went from 20:11:08 to 21:36:45 MST. No new Slurm submission was made.

**Inputs.** X tree `0a4f8f8c…`, checkpoint `fd2094f7…`, harness `closed_loop.py` `56487bf6…`, all unchanged and
recorded in the manifest before launch. Frozen trees, Stage 4a/4b artifacts and the four reserved X seeds are untouched.

## Verdict

One development seed, accelerated adaptation, six post-activation cohorts.

**The full causal chain was observed for the first time:**

1. Six site-only X-C updates were accepted and served.
2. They changed **10 of 288** post-activation site-cell decisions.
3. **One** of those changes made one class-1 packet arrive on time instead of expiring.

**Pooled post-activation result:** the adapting site delivered **20,608 of 366,848** offered bytes on time; the frozen
site delivered **20,480**. That is **+128 bytes (+0.035 percentage points)**.

This is one packet in one seed. It shows that the mechanism can reach packet service. It is **not** evidence of a
benefit, which needs independent seeds and paired uncertainty. Real deployment cadence is still untested.

## 1. What was on disk, and what was done now

| Item | Status | Evidence |
|---|---|---|
| Smoke pair, indices 40–42 (harness v1) | **complete, matched** (3/3 cohorts per arm) | `site_bench/runs/s4b/accel/{adapt,frozen}/arm.json` |
| Packet / continuity / clock / frozen audit | **complete** (Nov 25) | `SITE3_STAGE4B_AUDIT.md` |
| Long pair, indices 60–63 (s4b-v2, 2 + 2) | **complete, matched** (4/4 per arm) | `site_bench/runs/s4b/long_seed60/`, `SITE3_STAGE4B_LONG_REPORT.md` |
| Audit D re-verified now | sampled serving decisions identical with the global RNG scrambled (96/96); frozen serving sha v0 in every cohort of both runs | `site_bench/runs/s4b/rng_isolation_check.json` |
| **New:** pilot-protocol pair, indices 70–77 (2 + 6) | **complete, matched** (8/8 per arm) | `site_bench/runs/s4b/pilotproto_seed70/`, manifest `MANIFEST_PILOTPROTOCOL_SEED70.json` |
| Unverified | nothing claimed beyond this seed; deployment-cadence activation was not run physically (by design) | — |

## 2. Audit findings (from saved evidence; details in `SITE3_STAGE4B_AUDIT.md`)

**A. Packet accounting.**

* Offered bytes for cohorts 40/41/42 reconstruct exactly from the traffic RNG, per cell and per QoS class.
* Bytes are attributed by **original packet**. Each cohort is a closed episode, so the arrival and delivery cohorts
  coincide.
* Deadlines count from the arrival slot: class 0 → 8 TTIs, class 1 → 4, class 2 → 2.
* The 16-TTI cohort drains every packet, so **0 bytes are pending at close** (ClosedCohort asserts
  offered = timely + failed).
* "Failed" = **expired**: no queue cap exists, so overflow is impossible. The packet ledger (harness v2) confirms 0
  overflow and 0 unresolved bytes in all 12 cohorts of the v2 runs, and matches ClosedCohort exactly.
* **The repeated 2,944 is a coincidence of small counts** (23 packets). Other cohorts give 1,792–3,840.

**B. Physical continuity.** The experiment is **successive reset physical episodes with a continuing learner**, not
one continuous radio world.

* **Fresh per cohort:** queues, HARQ, pending ACKs, traffic and link RNG.
* **The same each cohort:** the layout-seeded channel and CSI-report trajectory.
* **Carried over:** the site actor weights, the learner's actor, Adam state, credit window and version counters.

**C. Publication clock**, using the same origin as each update batch:

* Accelerated: batch [s, s+16) → maturity, update, publication and first use all at s + 16 (simulated time paused for
  the update's wall time, about 27 s).
* Deployment cadence (19.7 s → 39,400 slots, +1 pickup): first use at s + 16 + 39,401.
  * Smoke pair (s = 16): **39,433**.
  * The 39,417 belongs to a test with s = 0.
  * Both are unit-tested.
* No 39,400-slot physical simulation was run.

**D. Frozen control.**

* The serving weights stay v0 throughout, and the shadow learner is a separate module that is never copied in.
* All learner updates run inside `fork_rng`, and sampling uses a dedicated per-(cohort, cell, TTI) generator,
  invariant to the global RNG (96/96).
* The frozen arm computes only the first shadow update (identical to the adapting arm's v1).
* The smoke run's later rejection in the frozen arm was the behaviour guard refusing v0 data for a v1 learner. It is
  **not an adaptation outcome**.

## 3. Pre-declared protocol (seed 70)

`site_bench/runs/s4b/MANIFEST_PILOTPROTOCOL_SEED70.json`, written before launch:

* **Seed:** indices 70–77 (fresh). One development seed; cohorts, slots and cells are not independent seeds.
* **Shift:** p 0.35 → 0.60 at index 71.
* **Kept as before:** sampled decoder, fixed prices, a three-cell site learner (window baseline, native PPO, guards on).
* **Update cadence:** one update attempt per cohort close, i.e. every **16 simulated slots**. Accepted updates
  activate at the next cohort.
* **Horizon:** 2 pre + **6 post-activation** cohorts per arm, with both prefixes run (a shared-prefix restore is not
  proven complete).
* **Primary metric:** pooled post-activation site timely / offered, adapt − frozen.
* **Stopping rule:** only completed matched cohorts count.

## 4. Per-cohort policy timeline and causal chain

| Cohort (slots) | Window | Adapting site policy | Update at close (adapting) | Frozen | Differing site-cell decisions (of 48) | Outcome differences |
|---|---|---|---|---|---:|---|
| 70 (0–15) | pre-shift | v0 | window fill (no update by design) | v0, same | 0 | none |
| 71 (16–31) | shift, before activation | v0 | **accepted → v1 `e5841eab…`** | identical v1 computed, **not published** | 0 | none |
| 72 (32–47) | post-activation 1 | **v1, first used at slot 32** | accepted → v2 `64159b43…` | v0 (no further shadow) | 2 (cell 1, TTIs 0 and 2) | none |
| 73 (48–63) | post 2 | v2 from slot 48 | accepted → v3 `8d1a8cdd…` | v0 | 0 | none |
| 74 (64–79) | post 3 | v3 from 64 | accepted → v4 `56210be9…` | v0 | 0 | none |
| 75 (80–95) | post 4 | v4 from 80 | accepted → v5 `018f4965…` | v0 | 1 (cell 2, TTI 9) | none |
| 76 (96–111) | post 5 | v5 from 96 | accepted → v6 `62133b64…` | v0 | 3 (cell 2, TTIs 5 and 7; cell 1, TTI 12) | none |
| 77 (112–127) | post 6 | v6 from 112 | accepted → v7 `a8fbcc7a…` (no later window) | v0 | 4 (cell 2, TTIs 5, 6, 7; cell 1, TTI 6) | **cell 1, UE 1 (class 1): timely at TTI 7 instead of expired** |

**Updates actually active: 6** (v1–v6), at slots 32, 48, 64, 80, 96 and 112. All updates (v1–v7) were accepted. There
were no genuine optimizer rejections in the adapting arm.

**The chain, in plain words:**

* **Did the learner accept an update?** Yes, all seven attempts, 2/2 PPO epochs each.
* **Did the scheduler use the new weights?** Yes: the recorded serving sha changes at every activation slot.
* **First differing action:** slot 32, cell 1, the first slot served by v1. **10 of 288** post-activation site-cell
  decisions differed (2 + 0 + 0 + 1 + 3 + 4).
* **Did a changed grant change ACKs, completions or deadlines?** In cohorts 72–76, no: per-UE, per-TTI ACK/expiry rows
  are identical. In cohort 77, cell 1's grant changed at TTI 6, and the per-UE rows then differ at TTI 7 for exactly one
  UE (UE 1, class 1).
  * Adapting arm: its 128-byte packet was ACK-confirmed on time; timely-completion delay 5 TTIs.
  * Frozen arm: that packet expired.
  * This is the **first and only observable outcome difference**. Each cohort is a closed episode, so it is directly
    attributable: no compounded divergence carries over.
* **Exogenous inputs stayed matched** in every cohort, including after actions diverged: offered traffic per UE, all 21
  cells, and the CSI-report digests (the channel input) per TTI. Random traffic and channel draws are distinguishable
  from action-dependent feedback; only the latter differed.

## 5. Paired service table (site 0 = cells 0–2; bytes)

| Window | Offered | Timely adapt | Timely frozen | Timely % adapt / frozen | Paired difference |
|---|---:|---:|---:|---:|---|
| pre-shift (70) | 41,984 | 3,328 | 3,328 | 7.927 / 7.927 | 0 |
| shift, before activation (71) | 62,464 | 3,712 | 3,712 | 5.943 / 5.943 | 0 |
| post 1 (72, v1) | 61,824 | 3,072 | 3,072 | 4.969 / 4.969 | 0 |
| post 2 (73, v2) | 63,360 | 3,200 | 3,200 | 5.051 / 5.051 | 0 |
| post 3 (74, v3) | 61,184 | 3,840 | 3,840 | 6.276 / 6.276 | 0 |
| post 4 (75, v4) | 61,056 | 3,456 | 3,456 | 5.660 / 5.660 | 0 |
| post 5 (76, v5) | 62,080 | 3,840 | 3,840 | 6.186 / 6.186 | 0 |
| post 6 (77, v6) | 57,344 | **3,200** | **3,072** | 5.580 / 5.357 | **+128 B, +0.223 pp** |
| **Primary: pooled post-activation (72–77)** | **366,848** | **20,608** | **20,480** | **5.618 / 5.583** | **+128 B, +0.035 pp** |

**Per QoS class, pooled post-activation** (denominators shown; no class lacks offered traffic):

| Class (deadline) | Offered | Timely adapt | Timely frozen | Difference |
|---|---:|---:|---:|---|
| 0 (8 TTIs) | 128,128 | 12,160 | 12,160 | 0 |
| 1 (4 TTIs) | 122,496 | **6,912** | **6,784** | **+128 B (+0.104 pp)** |
| 2 (2 TTIs) | 116,224 | 1,536 | 1,536 | 0 |

**Two kinds of deadline miss:**

* **Packet deadline misses in simulated radio time:** expired bytes are offered − timely. About 94 % of offered bytes
  expire under both arms.
* **Scheduler compute-deadline misses:** separate (Stage 4a). The best exact site scheduler takes at least 89 ms per
  0.5 ms slot, so it misses every slot. Accelerated simulation assumes grants are on time.

## 6. What this establishes, and what remains open

**Established, for this development seed under accelerated adaptation:**

* site-local X-C updates are accepted and served;
* they increasingly change site decisions (0 → 4 differing per cohort as updates accumulate);
* one changed grant changed one packet's deadline outcome, in the adapting arm's favour.

**Open:**

* **Whether there's any real benefit across seeds.** The +128 B is a single packet in one seed, with no uncertainty
  estimate.
* **Whether the effect grows with more updates.**
* **Behaviour at real deployment cadence.** At 19.7 s per update, the first activation would come about 39,400 slots
  after collection.
* **The low-service regime itself.** About 94 % of bytes expire, which limits what any reallocation can change.

## 7. Cost and pilot eligibility

* **Measured GPU time:** 10.2–10.4 min of wall time per matched cohort pair (both arms in parallel on one RTX 6000 Ada).
  The full 8-cohort pair took **85.6 min** (20:11:08 → 21:36:45).
* **Pilot eligibility:** this run **qualifies as one pilot seed** under its pre-declared protocol: harness s4b-v2 (hash
  unchanged), seed rule, shift, decoder, prices, three-cell learner, 2 + 6 horizon, and no deviation.
* **Updated pilot cost:** about **86 GPU-min per seed** with both prefixes, as measured.
  * 10 seeds ≈ **14.3 GPU-hours** on one GPU (about 7 h on two GPUs).
  * A proven-complete shared prefix would save about 2 × 10 min per seed (≈ 11 GPU-hours).
  * About 4 more seeds would fit in this allocation's remaining time (about 6 h 20 min).
  * The larger pilot is **not submitted**.

## 8. Commands, artifacts, hashes and tests

```bash
cd ~/ORAN_Site3_Deployment_Benchmark
./site_bench/s4b/run_seed70.sh          # reproduce/resume this pair (per-arm resume.pt; all 8 cohorts done)
python3 site_bench/s4b/analyze_long.py site_bench/runs/s4b/pilotproto_seed70
# next pilot seed k (fresh indices i0..i0+7, never 12-27/40-42/60-63/70-77 or the reserved seeds):
PY=~/miniconda3/envs/oran_scheduler/bin/python
for ARM in adapt frozen; do $PY site_bench/s4b/closed_loop.py --arm $ARM --mode accelerated --out site_bench/runs/s4b/pilotproto_seed<i0> --indices <i0>,...,<i0+7> --p-pre 0.35 --p-post 0.60 --shift-at 1 & done; wait
```

* **Artifacts:** `site_bench/runs/s4b/pilotproto_seed70/{adapt,frozen}/arm.json` (sha `b21895f5…` / `c94b3f36…`),
  `long_analysis.json` (`1e4bcd23…`) and per-arm `resume.pt`.
* **Code hashes:** `site_bench/s4b/SHA256SUMS`.
* **Tests: 43/43 pass,** run at 21:38 with the live fixture:
  * `test_stage4c.py` (5): complete matched horizon, identical pre-activation windows, matching and ledger checks every
    cohort, activation slots 32…112, frozen serving v0;
  * `test_stage4b.py`, `test_deploy_clock.py`, Stage 4a, the Stage 3f boundary tests and the live checks.
