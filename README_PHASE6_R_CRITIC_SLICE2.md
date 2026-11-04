# Architecture R Slice 2 — Local Full-Pool V64 Critic

## Intent

- Implements the independently parameterized **training-only** E64/V64 prefix critic described in the Phase IV architecture report (Sections 13, R.9, 22).
- Accepts all **40** full-pool UE rows, not the deployed actor's 10-UE shortlist.
- Two 59-token relational E64 blocks, two allocation-prefix-conditioned blocks.
- Previous-prefix incidence, reported rank, STOP, construction stage; never an unexecuted future action.
- 44 value components: original-packet reward, 40 equivariant per-UE costs and three per-class costs.
- Value masks remove only absent/nonadmitted UEs, not merely idle users with zero demand.
- Scored from only already-published causal reports/packet histories, never true physical H or unarrived ACKs.
- Independent critic and actor parameter sets; targets detach before masked MSE.

## What is NOT covered

- No 21-cell training-only attention aggregator or cross-cell gradient credit yet.
- No PPO objective/rollout storage/GAE connection, no real radio feature producer.
- No real Sionna interface. Synthetic causal fixture tests and a small critic-only benchmark only.
- No long training or performance claim.

## GPU acceptance

Run `sbatch scripts/run_phase6_r_critic_gpu.slurm` after installation. Review `.log` for:
`PHASE6_R_CRITIC_44_VALUE_AND_BACKPROP_PASS`,
`PHASE6_R_CRITIC_LOCAL_SMOKE_PASS`,
`PHASE6_R_CRITIC_GPU_ACCEPTANCE_PASS`.

The 36 GiB memory headroom target should be applied to a **later integrated actor+critic+Sionna** benchmark; this job records critic-only memory, which is not comparable to a full PHY training run.
