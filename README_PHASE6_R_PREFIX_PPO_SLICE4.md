# Architecture R, Slice 4 — physical-time prefix PPO numerical learner

**Parent:** committed/tagged `phase6-r-network-critic-slice3-v1` (source SHA of
`phase6_r_network_critic.py`: `4a77687b...`). **New files only**; no changes to
Phase V simulator or to R actor/critics. Install on `phase6/r-ppo-slice4`.

This slice implements the numerical loss-and-target core of Architecture R:

1. At each world TTI, 21 independent local R policies sample eight construction
   stages. Each stage chooses an 18-RBG **parallel categorical product**. A
   deterministic STOP/padding stage contributes no policy gradient. Nothing
   here advances the physical clock.
2. Training-only, full-40-UE V64 values for all 21 cells are computed *before*
   each stage (0..7) and at the final stage-8 prefix (pre-PHY). The input
   adapter reconstructs previous selected full-pool UEs using exact physical
   UE IDs, not shortlist positions. Published cross-cell reports are required.
3. Actual **public** original-packet increment vectors from the physical world
   must be supplied only at the stage-8 PHY boundary. The numerical kernel uses
   zero internal rewards/costs, `gamma_physical=1`, internal lambda=1 and
   physical GAE lambda=0.95. True terminal zeros bootstrap; rollout truncation
   requires an explicit frozen next-state bootstrap. It is illegal to infer
   terminal just because the local rollout buffer is full.
4. The frozen 21x43 nonnegative multiplier snapshot scalarizes the whole
   network: `(sum_c reward_adv - sum_{c,v} lambda[c,v]*cost_adv[c,v])/21`.
   Scale by one batch standard deviation **after** scalarization; never
   independently standardize a cost or the reward. Positive and negative
   original-demand costs retain their signs.
5. PPO ratio is computed from the **whole 18-RBG stage log-likelihood**, not
   separately clipped per RBG. The clipped surrogate and optional entropy
   regularizer normalize by *number of physical world TTIs*, not the count of
   sampled nonpadding stages. Diagnostic KL is accumulated per cell per TTI.
6. Per-component critic loss uses all 44 outputs and zeros only padded UE
   heads, with a fixed 44-component denominator per cell. Frozen targets have
   no gradient path to the live critic or actor.
7. Tests compare vector GAE against the independently implemented, validated
   Round-3 `compute_phase4_gae`, and exercise permutation/omission, mask
   rejection, full-pool prefix identity, clipping, truncation, and CUDA
   actor/critic backpropagation.

## Known limits — do not interpret synthetic metrics as training throughput

- The benchmark uses **synthetic** published-radio-shaped fixtures and synthetic
  packet feedback. **Zero Sionna physical TTIs are generated or learned from.**
  Any printed loss is a numerical test, not convergence evidence.
- It does **not** implement the real reported-radio feature producer, a
  time-spanning joint-world rollout collector, dual multipliers updated from
  real closed-cohort constraints, multiple PPO epochs, checkpoint/resume, or
  long-run training. These are the next integration slices.
- The network critic currently accepts all 21 cells at the same *stage*
  (synchronous stage-major prefixes); it cannot yet represent mixed prefix
  positions under an arbitrary conceptual serial cell-order construction.
  This discrepancy with the most general Phase IV joint-prefix derivation must
  be examined before claiming an exact joint sequential critic baseline.
- The numerical smoke performs a **full 21-cell** synthetic 8-stage
  forward/backward actor/critic update to identify CUDA issues early. Its speed
  and GPU memory must not be projected to real Sionna/actor/PPO training.

## Smoke and acceptance

CPU: `python scripts/run_phase6_r_ppo_smoke.py --device cpu --iterations 1`

GPU: `sbatch scripts/run_phase6_r_ppo_gpu.slurm`

Required markers:

- `PHASE6_R_PREFIX_PPO_PHYSICAL_GAE_PASS`
- `PHASE6_R_PREFIX_PPO_21LOCAL_POLICY_REPLAY_PASS`
- `PHASE6_R_PREFIX_PPO_ACTOR_CRITIC_BACKPROP_PASS`
- `PHASE6_R_PREFIX_PPO_SYNTHETIC_ONLY_PASS`
- `PHASE6_R_PREFIX_PPO_SLICE4_GPU_ACCEPTANCE_PASS`

**Do not commit before the CHPC GPU tests and memory/runtime benchmark pass.**
