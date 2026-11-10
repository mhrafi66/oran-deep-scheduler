# O-RAN Phase IV v1.1 — W matched held-out and strict resume equivalence

**Status:** Code and CPU regression verified; actual Sionna GPU outcomes are NOT claimed.

This release is **additive**: it does not modify the W v1.0 actor, critic,
trajectory, dual controller, trainer, or historical experiment. It provides
three new files: a read-only matched-evaluation runner, a strict v1.0 checkpoint
comparator, and their CPU regression tests. Also includes this README and a
progress tracker.

## Scientific reason

W's five successful, independently seeded v1.0 cohorts verify actor/critic/price
updates but cannot establish policy quality. v1.1 compares the deterministic
initial W actor with the trained W actor on IDENTICAL HELD-OUT channel and packet
seeds; includes a corrected reported-CSI SU-PF comparison, not full Nokia MU PF.
Both W policies receive the SAME frozen 21x43 service-price vector from the
trained checkpoint and see the same reporting/PHY rules.

## Install (on CHPC)

    cd ~/oran-phase4-integrated
    mkdir -p ~/oran-v11-patch
    unzip -q -o ~/ORAN_PHASE4_V11_W_VERIFICATION_PATCH.zip -d ~/oran-v11-patch
    python ~/oran-v11-patch/apply_v11.py ~/oran-phase4-integrated

## CPU tests

    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate oran_scheduler
    export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
    python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py

## Read-only GPU held-out evaluation (first gate)

    cd ~/oran-phase4-integrated
    CHECKPOINT="$HOME/ORAN_V10_W_20261109_233818/w_v10_checkpoint.pt"
    OUT="$HOME/ORAN_W_V11_MATCHED_$(date +%Y%m%d_%H%M%S)"
    python -u scripts/run_phase4_w_v11_matched_eval.py \
      --checkpoint "$CHECKPOINT" --out-dir "$OUT" --scenarios 4 --mode greedy \
      2>&1 | tee "$OUT.console.log"

Outputs: `scenarios.jsonl`, `summary.json`, `manifest.json`. The runner refuses
to overwrite an existing output directory. If interrupted, rerun the SAME
command with `--resume` and same `--scenarios` / `--mode` / `--out-dir`.
The reporter verifies W v1.0 source hashes and checkpoint SHA before and after.
A small scenario pilot cannot determine statistical dominance.

## Strict resume equivalence (second gate)

Use the SAME training seed/config for both new runs, and DO NOT modify v1.0
source until these tests conclude. This is a small extra GPU expense; use a
Slurm allocation, not a login CPU. Run from the canonical worktree:

    BASE="$HOME/ORAN_V11_EQUIV_$(date +%Y%m%d_%H%M%S)"
    python -u scripts/run_phase4_w_constrained_cohorts.py \
      --run-dir "$BASE.continuous" --episodes 4
    python -u scripts/run_phase4_w_constrained_cohorts.py \
      --run-dir "$BASE.split" --episodes 1
    python -u scripts/run_phase4_w_constrained_cohorts.py \
      --run-dir "$BASE.split" --episodes 4 --resume
    python scripts/check_phase4_w_v11_resume_equivalence.py \
      --continuous "$BASE.continuous/w_v10_checkpoint.pt" \
      --resumed "$BASE.split/w_v10_checkpoint.pt"

Expected success marker: `W_V11_RESUME_EQUIVALENCE ... "passed":true`.
This comparator checks actor, critic, adaptive eta/alpha, all optimizer moments,
service dual prices/ids, reports and RNG state. Exact equality might fail on
nondeterministic GPU kernels; record the FIRST mismatch and investigate rather
than relaxing correctness silently.

## Frozen designs and remaining gates

R prefix PPO; S sampled MPO + twin full-allocation Q; W V-MPO; X goal/bundle
prefix PPO; P causal Expert Iteration; T joint subset/allocation PPO.
The six independent GPU+Sionna full-scale jobs remain BLOCKED until architecture-
specific training gates, scaled physical evaluations, and an adversarial
**GPT-6 Astra** source audit are completed and any material issues resolved.

Status is not a comparative-results claim or a publication claim.
