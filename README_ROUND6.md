# Phase V Round 6 — Independent Certification Gates (not a blanket GO)

Starting point: `phase5/round5-fullband-phy`, commit `8470971`, clean.
This Round 6 patch is **additive**: no existing Round 1–5 source or tests are modified.

## What the added tests establish

1. A synthetic-but-coupled **21 actively transmitting cell** world, 21 independent packet
   ledgers, correct per-cell reward and all 43 costs, in normal/reverse commit order
   and with the same seeds. This uses intentionally mocked scalar PHY and TBS.
2. Explicit failure to treat a missing radio report as a trainable actor input.
3. A separate generated-Sionna **21 active BS / 21 UE / 18 PRB** GPU smoke; all
   independently frozen transmit beams enter a single shared 21-cell PHY event.
   Muting a neighboring cell must reduce its received interference, and reversing
   cell order must produce the same PHY and closed per-cell ledger outcomes.
4. Existing Round 5 **273 PRB two-active-cell** real Sionna integration and Round 3
   real PHY/HARQ regression are rerun in separate processes in the same job.
5. A source-code manifest records branch, commit and hashes of the Phase IV
   simulator modules. Manifest and Slurm logs are written outside the checkout.

## GO boundaries after a successful run

- GO: correctness-focused simulator diagnostics for the specific synthetic/real
  reduced-band and partial full-band experiments exercised by these tests.
- CONDITIONAL GO: implement and test new actor/critic interfaces on top of the
  opted-in Phase IV world. These **must** use actual published radio features,
  legal prefix/action tracing, and full-causal observations.
- NO-GO: claim that any of the six architecture trainers is fully integrated,
  or that 21 active-cell 273-PRB sustained training, PHY field calibration,
  realistic Doppler/report error statistics, true pilot/PMI feedback,
  stationary trained-policy comparisons, exact resume replay, or O-DU latency
  has been validated. These require distinct future work.

The Round 6 GPU 21-active case reuses **one Sionna-generated radio frame**
for its three drain slots. It tests coupling and packet accounting, **not**
long-horizon time variation. In the Round 5 full-band test, only two cells
transmit; the other 19 are silent. No trained RL actor is involved.

### Certification gate commands

```
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' python -m pytest -q -rs -p no:cacheprovider \
    tests/simulator/test_phase4_round6_certification.py
python scripts/run_phase4_round6_cpu_certification.py \
    --out "$HOME/ORAN_PhaseV_Round6_Source_Manifest.json"
sbatch --output="$HOME/ORAN_PhaseV_Round6_GPU_%j.log" \
    scripts/run_phase4_round6_gpu.slurm
```

**Do not commit or claim Round-6 acceptance before reviewing the CHPC outputs.**
