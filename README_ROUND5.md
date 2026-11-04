# Phase V, Round 5 — 273-PRB exact frequency geometry (opt-in)

**Pinned parent**: `7cc9bca` (Round 4, `phase5/round4-coupled-world`).

## Scope of the patch

1. `phase4_frequency_geometry.py` establishes the single immutable active
   273-PRB BWP: **18 RBGs** consisting of **17 × 16 PRBs + 1 × 1 PRB**.
   Each PRB is 12 subcarriers, so RBG span lengths are 17 × 192 + 12 =
   **3,276 active subcarriers**. The reduced 18 × 1 PRB geometry is preserved.
2. `phase4_causal_phy.py` and `phase4_coupled_phy.py` now support an explicit
   `rbg_subcarrier_spans` tuple. Report-only transmit planning and actual
   channel decoding use identical per-RBG slices. A geometry-tagged CSI report
   is required if explicit spans are used. Neighbor transmitters must agree on
   the physical frequency grid. No existing legacy Nokia code was edited.
3. `phase4_training_world.py` now explicitly accepts either 18/1 or 273/16
   as its grant bandwidth/rbg width. The final NR grant assembler still
   calculates one whole-TB MCS/TBS per UE from **actual PRB counts**.
4. `phase4_experiment_provenance.py` names independent deterministic seed
   domains and calculates the raw complex-channel tensor memory requirement
   before generating a full-band Sionna microbatch.
5. Full-band GPU smoke: a 21-BS Sionna topology, two physical UEs, two active
   local cells, 19 silent cells, exact first and last RBGs, actual 273-PRB
   Sionna channel, frozen report-based precoders, coupled receive SINR,
   Sionna link abstraction and NR grant sizing, closed original-packet ledger.
   An actual Sionna generated channel is used for one transmitting TTI; the
   two following silent drain TTIs reuse it. This is **not** a long temporal
   channel-aging experiment.
6. Controlled fixed-MCS low/high-SINR Sionna PHYAbstraction check and explicit
   GPU timing/peak-memory instrumentation.

## Critical bounds and remaining work

- Only the *new opt-in Phase IV* paths support unequal RBG spans. Older Nokia
  `schedule_evaluator.py`, `rank_diagnostic.py`, `ppo_sionna_chunked.py` and
  general-purpose `csi.py` still assume uniform RBG width. They are **not**
  certified for 273 PRBs. Full-band RL cannot reuse them without adaptation.
- The full-band CSI report is a **historical-frame ideal-SVD surrogate** (one
  representative SC per RBG), not measured pilot/PMI/RI feedback. RBG scores
  are weighted by width to avoid treating the 1-PRB band as a 16-PRB band.
- The transmitter regularizer uses a reported disturbance floor rather than a
  calibrated imperfect-CSI interference predictor. The one-symbol channel is
  replicated over 14 symbols for NR BLER abstraction; it is not a bit-accurate
  transmitter/decoder or empirical BLER calibration.
- One full h_freq tensor with 2 UEs, 21 BS, 4 RX ports, 192 TX ports, 1
  symbol and 3,276 SC takes about 845 MB in complex64, *before* Sionna
  intermediates. A 40-/840-UE all-BS tensor is a different, much larger
  undertaking. The GPU smoke refuses a microbatch exceeding 25% of free GPU
  memory for raw H; this is a conservative **raw H check only**, not a proof
  that the Sionna generation workspace will fit.
- `Phase4SeedPlan` names reproducible RNG domains. The original packet engine
  still uses sequential random draws within each cell; truly action-keyed
  common randomness and resume-exact validation across differing policies
  remain future work, not something this code claims to have solved.
- No sustained 21-active-cell traffic, 100-MHz policy training, calibrated
  BLER field study, long-horizon temporal coherence, measured O-DU p99
  latency, or full-network throughput claim is made.
- All new paths are optional; the original Nokia PF/1LDS reproduction and
  reduced-band Round 1–4 tests are intentionally preserved.

## Acceptance gates

- `python scripts/run_phase4_round5_cpu_smoke.py`
- Targeted pytest regression suite of Round 1–5 plus NR grants.
- `sbatch scripts/run_phase4_round5_gpu.slurm` on allocated CHPC GPU.
- Required full-band markers:

```
ROUND5_273PRB_GEOMETRY_PASS
ROUND5_LAST_RBG_1PRB_GRANT_PASS
PHASE4_ROUND5_REAL_SIONNA_273PRB_SPANS_PASS
PHASE4_ROUND5_REAL_SIONNA_COUPLED_ORDER_PASS
PHASE4_ROUND5_FIXED_MCS_BLER_SANITY_PASS
PHASE4_ROUND5_FULLBAND_PACKET_LEDGER_PASS
ROUND5_REAL_SIONNA_FULLBAND_PASS
ROUND5_FULLBAND_GPU_PASS
```

**Do not commit or claim Round-5 acceptance before reviewing the CHPC GPU log.**
