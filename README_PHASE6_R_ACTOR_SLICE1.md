# Phase VI / Architecture R — Slice 1: Actor E64/D64 and exact action-trace interface

Pinned prerequisite: Phase V six-round simulator foundation, commit `6bc9059`.

**This is a deliberately limited, opt-in implementation slice; it does not alter any Phase V simulator or Nokia baseline source file.**

## What is implemented

- `from_phase4` gathers exactly up to ten full-pool user rows from `Phase4CausalTensors`, retaining original stable UE IDs and masking any padding. It **rejects `radio_complete=False`** and future reports. Radio-derived tensors come from existing Phase V public-provider fields. Missing report uses rank-one fallback; it does not automatically ban a user.
- Packet MLP 14→32→32; masked mean/max packet pooling; eight-snapshot history MLP 48→32→32; 112→64 user projection.
- 29 causal tokens (10 UEs +18 RBGs + global), two pre-LN four-head width-64 attention blocks, FFN 128, typed attention biases and per-band pair/edge features.
- Cached E64 encoding once per physical TTI. D64 eight sequential stages; each stage comprises 18 conditionally independent 11-way categorical decisions (STOP + ten candidates), with exact full-stage log likelihood (sum of 18 heads).
- Strict **absorbing STOP** on each RBG, candidate duplication prevention, new-data RBG/HARQ reservation masks, user/padding/eligibility masks, rank≤2 and 16-stream capacity per RBG. An all-STOP allocation is valid.
- Full eight-stage action trace, legality masks, stage entropies, exact `rollout(..., actions=recorded_actions)` re-scoring for future PPO. Final `DownlinkSchedulingDecision` uses original physical full-pool UE IDs and an [8,18] `CellAllocation`.
- Actor-only finite-gradient/memory/timing smoke for CPU and GPU.

## Strict limitations / next slices

1. The smoke uses deliberately **synthetic published-report-shaped fixtures**, not Sionna-generated CQI/PMI/rank reports. We must implement a causally correct **real-radio feature adapter** before scientific learning.
2. No full-pool 44-output V64 critic, cross-cell critic, PPO update, dual learner, live TTI actor-to-PHY bridge, rollout storage, long training, or meaningful learning evaluation is claimed yet.
3. The existing temporary Phase V opt-in radio source's normalized `pair` features must be backed by a physically meaningful *published* PMI/RI basis before training on them.
4. The GPU benchmark measures **actor forward+backward+optimizer time and memory only**, not end-to-end Sionna simulator time or O-DU deployment latency.
5. The raw report-time masks in `RObservation` ensure interfaces are shape-correct and non-anticipating by construction. They do not certify the upstream radio-provider is causally correct or calibrated.

## Acceptance tests

```bash
PYTHONPATH=src python -m pytest -q -x -p no:cacheprovider tests/rl/test_phase6_r_actor.py
PYTHONPATH=src python scripts/run_phase6_r_actor_smoke.py --device cpu --iters 4
# Under an allocated CHPC GPU:
PYTHONPATH=src python scripts/run_phase6_r_actor_smoke.py --device cuda:0 --iters 15 --memory-ceiling-gib 36
```

No completed training run is expected from this patch. Preserve the Phase V tagged simulator checkpoint and commit this slice only after CHPC CPU and GPU acceptance.
