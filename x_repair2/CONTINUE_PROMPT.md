Continue the Architecture X investigation from `ORAN_X_Credit_Repair.zip`.

1. Verify `SOURCE_SHA256` against the recomputed fingerprint and run `sha256sum -c SHA256SUMS.txt`.
2. Read `x_repair2/README.md`, `ROOT_CAUSE.md` and `REPORT.md`.

State:
- The native X advantage is an uncentered world return (critic exactly 0), and its update directions push residual STOP
  in 10/12 cohorts.
- Cell-immediate credit (x_credit.py) feeds the unchanged native PPO.
- On CPU, C (credit, per-cohort PPO) learns the stochastic policy in 3/3 replicates. Its greedy gain is positive on pilot
  and confirmation but −1.47 pp on the fresh split in 2/3, so it is not proven.
- The predeclared candidate D (pooled blocks) fails.
- Nothing has run on CUDA.

Next:
1. If the user has authorized it, they submit `bash chpc_x/submit_x_gpu_acceptance.sh` (candidate C, extra seeds
   25790023 25791032 25792041 25793050). Read `acceptance/ACCEPTANCE.json`, `acceptance/EXTRA_SPLIT.json` and
   `ENGINEERING_STATUS.json`. Exit 0 is the only PASS.
2. Run the job-16852770 history collection and probe (chpc_x/README_CHPC_X.md §1) and report the first recorded
   zero-service step only if the step files exist.
3. If C still fails on greedy, the open question is greedy brittleness. The initial greedy policy is "every legal UE on
   every band", and single decisions rarely change outcomes. Measure margin growth over cohorts before adding any
   control, and do not lower α or relax acceptance thresholds.

Do not submit Slurm jobs without explicit authorization. Do not ban STOP, fabricate completions or modify the PHY.
