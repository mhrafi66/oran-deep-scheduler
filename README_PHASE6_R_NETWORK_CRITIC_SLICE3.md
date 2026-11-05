# Architecture R Slice 3 — 21-cell training-only prefix critic

Scope: build a shared-weight full-pool V64 per-cell encoder and two 64-wide,
4-head cell-attention blocks over exactly 21 cell tokens and 1 global token.
The outputs are 21 x (reward + 40 UE constraints + 3 class constraints),
with 903 per-cell constraint values in total. **This is not a centralized actor.**

The training-only input contains full pools for each of 21 local cells and
arrived, published *directed* interference-summary features. Invalid/missing
cross-cell measurements have explicit validity bits and zeroed data. All
cells must belong to the same physical TTI and prefix stage. A local actor
never reads the cross-cell critic inputs.

## Verified contracts

- 21 by 44 output shape, mask padded UE heads only, retain omitted admitted UE.
- 21-cell reordering equivariance for reorder of observations and link matrix.
- Cross-cell learning signal (critic output of cell 0 depends on features of
  cell 7); gradients through both local V64 and cell-attention weights.
- No future-dated CSI or cross-cell summaries; provenance must be `published:`.
- Exact same single-cell V64 encoder as previously validated Slice 2;
  no simulator or actor source modified.
- Per-cell prefix conditioned on *previous*, committed actions, not the
  unexecuted next action. No inference-time use of the network critic.

## Limitations

- Synthetic causal fixture only. Does not synthesize published radio features
  from real Sionna or calibrate link reports.
- Not a temporal PPO learner, no C7 componentwise targets, no synchronized
  rollout collector. No parameter training against actual physical feedback.
- Benchmark timing covers only a 21-cell critic optimization step and does
  not predict end-to-end Sionna training time.
- This implementation shares each cell's local V64 encoder and uses
  cross-cell enrichment on its 44 heads; needs a later integrated interface
  acceptance before it serves live training.

## CHPC GPU acceptance

Run `sbatch scripts/run_phase6_r_network_critic_gpu.slurm` after the patch.
Expect `PHASE6_R_NETWORK_CRITIC_GPU_ACCEPTANCE_PASS` and inspect peak CUDA
reserved bytes against the 36 GiB component-only ceiling.
