# Stage 4b long paired run: one development seed, accelerated adaptation

**Run.** Node `notch447`, Slurm job 17473747, 2026-11-25, 16:35:12–17:18:08 MST. Harness s4b-v2. Both arms ran in
parallel on one RTX 6000 Ada. Pre-declared protocol: `site_bench/runs/s4b/MANIFEST_LONG_PREREGISTERED.json`, written
before launch. Audit: `SITE3_STAGE4B_AUDIT.md`.

**This is ONE development seed** (cohort indices 60–63). Cohorts and cell decisions are not independent seeds.

**Convention.** Centralized simulation training is one shared model per architecture per run over all active cells.
This is a one-site deployment intervention: only site 0 (cells 0–2) adapts, from its own three cells, while the other
18 cells serve v0 in both arms.

## Audit findings (summary; details in `SITE3_STAGE4B_AUDIT.md`)

* **Offered bytes for smoke cohorts 40/41/42 reconstruct exactly** from the traffic RNG alone, per cell and per class.
* **The repeated 2,944 timely bytes is a coincidence,** not a cap: six other cohorts give 1,792–2,944.
* **Bytes are attributed by original packet,** and each cohort is a closed episode. Class deadlines are 8/4/2 TTIs,
  counted from the arrival slot. The 16-TTI cohort length drains every packet, so **nothing is pending at close**.
* **"Failed" = deadline expiry.** Overflow is impossible because there is no queue cap. The v2 ledger confirms 0
  overflow and 0 unresolved bytes in every cohort below.
* **Cohorts are successive physical episodes with a continuing learner.**
  * Queues, HARQ, pending ACKs and traffic are fresh per cohort.
  * The channel and CSI reports replay the same layout-seeded 16-TTI trajectory every cohort.
  * The site actor, the learner's actor, Adam state and credit window persist.
* **Timeline, from one origin:**
  * accelerated: publication and first use at the next cohort's first slot;
  * deployment cadence (39,400-slot delay): first use at batch end + 39,401. For the smoke pair that is 39,433; the
    earlier 39,417 came from a test whose batch started at slot 0 (now labelled).
* **Frozen control:** the serving actor is v0 throughout. The frozen arm computes only the first shadow update. All
  learner updates run under `fork_rng`.

## Event timeline (slots = 0.5 ms site TTIs; one cohort = 16 slots)

| Slot | Adapting arm | Frozen arm |
|---:|---|---|
| 0–15 | cohort 60, p = 0.35, site v0 `34834b56…` | same |
| 16 | closed; credit window filled (no update by design) | same |
| 16–31 | cohort 61, **shift p = 0.60**, v0 | same |
| 32 | update accepted (2/2 epochs) → **v1 `e6e6385a…`**; **activated, first use slot 32** | identical v1, **not published**; serves v0 |
| 32–47 | cohort 62 with **v1** | v0 |
| 48 | update on v1-generated data accepted → **v2 `e0fb662b…`**; **activated, first use slot 48** | no shadow update (bounded, by design) |
| 48–63 | cohort 63 with **v2** | v0 |
| 64 | update accepted → v3 `b57310e6…`, published (no later window) | — |

**Sample age at activation:** 0–16 slots (training data from the immediately preceding cohort). The effective update
interval is 16 slots.

## Per-cohort checks and outcomes (site 0)

| Window | Site policy (adapt / frozen) | Differing site-cell decisions (of 48) | TTIs with different per-UE ACK/expiry | CSI-report digests identical | Exogenous offered identical | Ledger = ClosedCohort; overflow / unresolved |
|---|---|---:|---|---|---|---|
| pre-shift (60) | v0 / v0 | 0 | none | yes | yes | yes; 0 / 0 |
| post-shift, before activation (61) | v0 / v0 | 0 | none | yes | yes | yes; 0 / 0 |
| **post-activation 1 (62)** | **v1** / v0 | **0** | none | yes | yes | yes; 0 / 0 |
| **post-activation 2 (63)** | **v2** / v0 | **11** (cell 1 ×10, cell 2 ×1) | TTIs 4–13 (22 per-UE expiry events, all in cell 1) | yes | yes | yes; 0 / 0 |

**First action divergence:** cohort 63, TTI 0, cell 1 = **global slot 48**. That is the first slot using v2, after two
successive accepted updates.

**Did the changed grants change outcomes?** They changed **deadline-expiry timing** but not completions:

* 22 per-UE, per-TTI expiry events in cell 1 (UEs 0, 9, 20, 25, 39) moved by one or two TTIs. The same packets expired,
  at different TTIs, because the expiry decision waits for pending HARQ feedback on a transmitted packet.
* **No ACK-confirmed timely completion changed.** Per-cell timely bytes, expired bytes and timely-completion delay
  histograms are identical in both arms.

**Service, bytes (adapt vs frozen):**

| Window | Arrival p | Offered | Timely adapt | Timely frozen | Timely % adapt / frozen | Paired difference |
|---|---:|---:|---:|---:|---:|---|
| pre-shift | 0.35 | 44,928 | 2,816 | 2,816 | 6.268 / 6.268 | 0 B, 0.0 pp |
| post-shift, before activation | 0.60 | 60,288 | 3,584 | 3,584 | 5.945 / 5.945 | 0 B, 0.0 pp |
| post-activation 1 (v1) | 0.60 | 59,904 | 3,072 | 3,072 | 5.128 / 5.128 | 0 B, 0.0 pp |
| post-activation 2 (v2) | 0.60 | 62,336 | 3,584 | 3,584 | 5.749 / 5.749 | 0 B, 0.0 pp |
| **Primary: pooled post-activation (62 + 63)** | | **122,240** | **6,656** | **6,656** | **5.445 / 5.445** | **0 B, 0.0 pp** |

**Per cell, post-activation 2:** cell 0 640 / 21,760; cell 1 384 / 19,840; cell 2 2,560 / 20,736. These are identical
in both arms.

**Per QoS class, pooled post-activation** (denominators shown; every class has offered traffic):

| Class (deadline) | Offered | Timely adapt | Timely frozen |
|---|---:|---:|---:|
| 0 (8 TTIs) | 42,752 | 3,840 | 3,840 |
| 1 (4 TTIs) | 38,912 | 1,920 | 1,920 |
| 2 (2 TTIs) | 40,576 | 896 | 896 |

**Two kinds of deadline miss:**

* **Packet deadline misses in simulated radio time** are the expired bytes: 42,112–58,752 per cohort (58,752 in cohort
  63), identical in both arms.
* **Scheduler compute-deadline misses** (Stage 4a, wall clock) are separate: the best exact site scheduler takes at
  least 89 ms per 0.5 ms slot, so it misses every slot. Accelerated simulation assumes on-time grants.

## What this longer trajectory tells us

1. **The harness is sound.** Pre-activation windows are identical; exogenous traffic and CSI reports stay matched after
   actions diverge; the ledger reconciles exactly; activation, version tracking and the behaviour checks all work.
2. **Policy movement per update is small, but it accumulates.** One accepted update (v1) changed 0/48 sampled site
   decisions; two (v2) changed 11/48.
3. **In this seed, those changes did not alter packet service.** The changed grants only shifted when expiring packets
   were declared expired. That is expected when about 95 % of offered bytes miss their deadline under the starting
   policy: re-allocating RBGs among packets that cannot meet a 2–4 TTI budget changes nothing measurable.
4. **This is an informative null for one development seed. It is not evidence that adaptation fails or works.**
   Detecting a service effect needs more post-activation cohorts (decisions keep diverging with each update) and
   independent seeds, with paired uncertainty.

## Cost and eligibility

* **GPU time:** about 10.3 min of wall time per completed cohort pair, with both arms in parallel on one GPU (per-arm
  TTI wall sums 9.9–10.4 min). The whole 4-cohort pair took 43 min. The planned pilot of 10 seeds × (2 shared + 6 post
  per arm) is ≈ 11 GPU-hours, unchanged from the Stage 4b estimate.
* **Pilot eligibility:** the protocol matches the planned pilot in harness version (s4b-v2), seed rule, shift, decoder,
  prices and site restriction, but **not in horizon** (2 post-activation cohorts against the planned 6). This run
  therefore stays **exploratory**. It must not be pooled into the pilot. The smoke pair (harness v1, 1 post-activation
  cohort) is also exploratory.

## Commands and resume

```bash
cd ~/ORAN_Site3_Deployment_Benchmark
./site_bench/s4b/run_long.sh                  # (re)runs both arms; resumes per arm from long_seed60/<arm>/resume.pt (all 4 cohorts done now)
python3 site_bench/s4b/analyze_long.py site_bench/runs/s4b/long_seed60
# planned pilot, per fresh seed (needs a Slurm GPU job; ~66 GPU-min per seed if prefixes are shared, ~83 without):
PY=~/miniconda3/envs/oran_scheduler/bin/python
$PY site_bench/s4b/closed_loop.py --arm adapt  --mode accelerated --out site_bench/runs/s4b/pilot_seed<k> --indices <i0>,...,<i0+7> --p-pre 0.35 --p-post 0.60 --shift-at 1
$PY site_bench/s4b/closed_loop.py --arm frozen --mode accelerated --out site_bench/runs/s4b/pilot_seed<k> --indices <i0>,...,<i0+7> --p-pre 0.35 --p-post 0.60 --shift-at 1
```

**Extending this run** (adding cohorts 64+ to the same arms) would change the horizon after seeing outcomes. It may only
be done as a labelled exploratory continuation, never counted in the pilot.

## Files

* `site_bench/runs/s4b/long_seed60/`: `{adapt,frozen}/arm.json`, `resume.pt`, `long_analysis.json`, `pytest.txt`.
* Code: `site_bench/s4b/` (`SHA256SUMS`).
* Tests: **38/38 pass** with the live fixture (17:21); the automatic post-run pass skipped the 2 live tests,
  which need the node-local fixture.
