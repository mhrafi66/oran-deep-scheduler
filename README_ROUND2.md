# Phase V — Round 2: Causal report/physical-channel separation

This is an opt-in scientific **diagnostic** for the `ad2dbe09` repository plus
Round-1 commit `a5092b4`. Do not use it yet for Phase IV learning.

## Why this patch exists

The old Task-7 temporal-CSI smoke selected the RZF beam and MCS using actual
current CSI/SINR despite a delayed public channel report. In this path only:

1. `freeze_transmitter_from_report`: accepts *published report CSI only*.
   It derives Sionna RZF from reported effective channels, picks a noise-only
   report-side RZF regularizer, and predicts post-RZF band SINR from the
   report's per-RBG channel snapshot. The initial scalar estimated-interference
   floor defaults to zero; it may be raised from an independently supplied
   report-only estimate. It does not read hidden current H. Both RZF and the
   selected MCS therefore remain frozen under a counterfactual hidden H change.
2. `decode_frozen_plan`: accepts the frozen plan and actual H, applies the
   *already chosen* beam to calculate post-MRC actual SINR. For now actual
   inter-cell interference remains the repo's isotropic always-loaded model.
3. `finalize_causal_whole_grant_links`: chooses Sionna ILLA MCS **on report-
   predicted SINR**, then evaluates PHYAbstraction TBLER **using actual SINR
   at the fixed selected MCS**. Returns the existing `WholeGrantLink` objects
   for existing NR grant sizing.

The modified script `run_service_aware_temporal_csi_smoke.py` has a new
`--phase4-causal` flag; the historical diagnostic remains the default and is
otherwise unchanged. This patch neither changes Nokia PPO nor wires Round 1
into the actual service-aware runner. Both are deliberate Round 3 work.

## Important scope boundaries

- 18 equal-sized RBGs only (18 PRBs, 12 subcarriers per RBG).
- One evaluated serving cell; no action-dependent neighboring schedulers.
- Published CSI uses an ideal-SVD **surrogate**, not calibrated 3GPP PMI or
  imperfect-pilot estimation. It estimates a frequency-flat representative
  channel per band, not the hidden frequency-selective physical channel.
- The existing Task-7 report adapter uses an **explicit perfect-CSI bootstrap**
  at TTI 0 even for positive report delay; exclude bootstrap from claims about
  steady-state delayed reporting.
- RZF alpha currently uses report-side noise and an optional declared fixed
  disturbance floor; it does **not** use hidden current interference. This
  may be pessimistic or optimistic and requires calibration/ablation.
- Whole-TB TBLER is Sionna system-level link abstraction, not bit-level CRC.
- One physical slot is explicitly 0.0005 s in this opt-in plan, but the old
  trainer's temporal configuration has not yet been reconciled globally.
- Real multi-cell beam-dependent interference and full 273-PRB carrier belong
  to later simulator improvement rounds.

## Evidence gates

CPU: `tests/simulator/test_phase4_causal_phy.py` validates report/actual
separation, model callbacks, ID & clock guards, empty allocation, and MCS
invariance with test-only mocked physics.

GPU: `tests/simulator/test_phase4_causal_phy_sionna.py` uses the real Sionna
RZF, ILLA, and PHYAbstraction on controlled complex channels. The Task-7
`--real-sionna --phase4-causal` smoke additionally uses Sionna UMa with a
short correlated channel window, verifies the hidden-current-channel
counterfactual and exercises existing NR whole-grant linkage.

The tests explicitly do NOT establish calibrated BLER, correct neighbor
scheduling, perfect real-world CSI, or Phase-IV training readiness.

## CHPC job

After CPU tests on the login node, submit on Notchpeak:

```bash
sbatch --output="$HOME/ORAN_PhaseV_Round2_GPU_%j.log" scripts/run_phase4_round2_gpu.slurm
```

When the job ends, inspect the resulting log and verify the exact final marker
`ROUND2_CAUSAL_GPU_PASS`. Do not infer a pass from a submitted or pending job.
