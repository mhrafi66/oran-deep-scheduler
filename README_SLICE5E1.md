# Architecture R Slice 5E1 — first real-physical PPO optimizer update

Parent Git checkpoint: 369e04b, phase6-r-ppo-minibatch-slice5d2b-v1.

The new script copies the exact successful 5D2B real-Sionna data collection,
critic, GAE and policy replay. AFTER the no-grad simulation and evidence audit,
it runs one real Adam actor step (LR 1e-5) and one real Adam critic step
(LR 2e-5) on the frozen physical batch. The critic loss streams ALL 81
TTI/prefix forward+backward passes one at a time to avoid large autograd
activation graphs. It compares the streamed loss with the reference frozen
44-component Slice-4 loss. It verifies nonzero finite gradients, parameter
changes in BOTH networks, policy KL and maximum per-active-stage logp drift.
If any invariant fails, model weights are rolled back.

Scope: first optimizer-step acceptance. Not a convergence/throughput study,
not training on 21 *active* cells, and the rollout actor remains untrained.
Do not commit until tested on the allocated GPU.

Files:
- src/oran_scheduler/rl/phase6_r_physical_update.py
- tests/rl/test_phase6_r_physical_update.py
- scripts/run_phase6_r_5e1_first_ppo_update.py

CPU-focused tests: 3 passed in reconstructed environment.
Real-GPU test: NOT run in local environment (requires CHPC Sionna/CUDA).

One direct execution (inside an active compute-node allocation):
  conda activate oran_scheduler
  cd ~/oran-deep-scheduler-unified
  export PYTHONPATH="$PWD/src:$PWD"
  python -u scripts/run_phase6_r_5e1_first_ppo_update.py \
    2>&1 | tee "$HOME/ORAN_PhaseVI_R_5E1_DIRECT.log"

Expected terminal marker:
  R_SLICE5E1_REAL_PHYSICAL_PPO_UPDATE_GPU_ACCEPTANCE_PASS

After a successful GPU run, the updated actor/critic model weights are saved
atomically to ~/ORAN_PhaseVI_R_5E1_first_update.pt. This first-step smoke
checkpoint does not include optimizer moments and is not a convergence result.
