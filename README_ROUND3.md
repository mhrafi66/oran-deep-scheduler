# Phase V, Round 3 — Causal single-cell physical-TTI training-world contract

**Pinned base:** `4e4aa03` on branch `phase5/round2-causal-phy`, clean working tree.
**Patch branch:** `phase5/round3-training-world`.
**Research scope:** One locally scheduled cell, 40 stable admitted slots (zero padded), 18 reduced-band RBGs. No neural actor/critic is installed. The legacy Nokia PPO path remains unchanged.

## What this patch changes

1. `phase4_packet_world.py` (Round 1): publish exact reserved original-byte packet ranges, and public UE NACK indices at feedback time. Resolve expired, publicly NACKed HARQ processes even if the policy declines to retry, preventing an unclosed cohort. No hidden decode flag becomes visible before ACK.
2. `phase4_causal_phy.py` (Round 2): optional `forced_mcs_by_candidate` argument to retain the initial MCS for HARQ retransmissions. ILLA still determines initial transmission MCS from published CSI; PHYAbstraction uses the fixed MCS and true receive SINR to evaluate BLER. Backward-compatible when forced mapping is omitted.
3. `phase4_objective.py`: event-driven exact original-demand ledger, completion reward C1, 40 original-demand costs C2, three packet-class costs C3. No partial-byte reward. 43 raw cost dimensions per cell. Explicit `(UE,flow) -> class 0/1/2` is required: never infer class from an arbitrary 5QI number. Event claims are checked against immutable offers; cohort closure verifies every offered original has one outcome. Dual multipliers are separate/frozen; updates require four explicit fresh complete-cohort identifiers.
4. `phase4_observation.py`: bounded, causal observation schema with tensor shapes from Phase IV §12: UE `[40,16]`, packet `[40,4,14]`, history `[40,8,6]`, edge `[40,18,8]`, pair `[18,40,40,4]`, RBG `[18,6]`, global `[12]`, prefix `[18,10,5]`, plus Boolean masks. Uses only PUBLIC queue/HARQ events and validated *published* radio feature inputs. Missing radio is marked invalid, never silently passed off as true CSI. The radio feature supplier must be validated/calibrated separately before actual model training.
5. `phase4_training_world.py`: one physical TTI per completed allocation, the official Round 1 packet engine, explicit Round 2 whole-grant causal PHY callback, final NR grant sizing, immutable event increments, drain/closure logic, pending-HARQ public reservations and fail-fast retry matching (RBG, layers, MCS and TBS). The callback receives public retry metadata so it can pass forced MCS to the causal PHY. The actor receives no current true H or private TB success.
6. `rl/phase4_trace.py`: GAE for raw 44-vector reward/cost components; internal steps have zero reward/cost, gamma=1, lambda=1; each physical boundary has gamma=1 and lambda=.95; real terminal gamma=0; truncation bootstraps. No legacy PPO optimizer is modified.
7. CPU regressions and a real-Sionna GPU integration smoke, including a controlled failed-first-attempt / fixed-MCS retry case.

## Scientific invariants

- Original packet payload credited *once* at public feedback, provided last necessary decode is timely; no reward for partial success.
- Offered D is immutable at arrival and retained under overflow, omission from TDS, expiry or partial transmission.
- Costs: `C2[u]=(0.8*D[u]-Y[u])*8/1e6`, `C3[k]=(M[k]-epsilon[k]*D[k])*8/1e6`, `epsilon=(.05,.10,.20)`; C1=Y*8/1e6. Values in Mbit-equivalent units.
- One real 0.5ms physical TTI per `step`. `prefix_count` only records a trace length. Physical time / channel / arrival generation MUST NOT advance on a prefix action.
- Arrival clock stops after injection TTIs, drain continues for deadline+ACK; unresolved originals at terminal raise (do not silently score).
- The public feature builder is deterministic under fixed published reports, history, arrivals and public HARQ feedback. It must not receive true H, private ACK flags, raw future traffic seeds or teacher labels.
- New data may not share a retransmission RBG; retransmission must match original TB geometry and MCS. The existing PHY adapter must explicitly use `forced_mcs_by_candidate` on retransmission.

## Limitations and explicit non-claims

**This is not a 21-cell coupled simulator, not a 100 MHz PHY, not a completed PPO learner, and not certification for all six models.** Existing Nokia PPO remains on its independent legacy aggregate-throughput environment. The new opt-in world provides a stable step/ledger interface for future R/S/W/X/P/T actors. The 21-cell action-dependent interference/world barrier is Round 4. The 273-PRB variable-width RBG PHY is Round 5. Architecture-specific policies, centralized critics, full-world replay, scenario planning and deployment inference remain subsequent work.

The GPU smoke uses an ideal-SVD report *surrogate* and legacy always-active isotropic neighbors; it does not calibrate CSI error, CQI, full-band BLER or network-level interference. It uses a one-cell/one-UE 5-TTI miniature cohort, not the 4,624-TTI production episode. The second GPU fixture deliberately forces TB error probabilities to 1 then 0 to exercise HARQ identity, but all RZF/MCS/NR sizing and actual-channel SINR are still calculated. The first GPU fixture uses genuine generated-channel TBLER. These must not be confused.

The canonical radio numeric schema is pluggable: the ideal-SVD smoke fills *surrogates* for CQI/edge/pair fields. Calibrated quantitative feature producers, report loss/quantization, complete identity-stable history and R/X dynamic prefix features require further work. No machine-learning training should begin merely because the GPU smoke passes.

Event-time convention: transition `t` records public offer/ACK/failure events visible at the start of TTI `t`; this is the same physical event timestamp as C1-C3, not a zero-latency reward from action `t`. In a future PPO collector, align samples to the correct transition and preserve the delayed credit path (do not reassign ACK to the earlier private decode).

The full prescribed Phase IV dual optimization schedule (four independently seeded evaluation cohorts after completed training blocks) is **not** run by this patch. The provided dual controller only implements frozen snapshots and calibrated update arithmetic.

## Verification

CPU (with torch and pytest; no GPU needed):

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/run_phase4_round3_cpu_smoke.py
python -m pytest -q -rs -p no:cacheprovider \
  tests/simulator/test_phase4_packet_world.py \
  tests/simulator/test_phase4_causal_phy.py \
  tests/simulator/test_phase4_causal_phy_sionna.py \
  tests/simulator/test_phase4_round3_world.py \
  tests/rl/test_phase4_trace.py \
  tests/simulator/test_service_aware_traffic.py \
  tests/simulator/test_service_aware_transmission.py \
  tests/simulator/test_service_aware_harq.py \
  tests/simulator/test_service_aware_observation.py \
  tests/simulator/test_service_aware_temporal_csi.py
```

GPU: submit the included Slurm script on the Notchpeak `soc-gpu-np` allocation. Verify all `PHASE4_ROUND3_...PASS` and final `ROUND3_WORLD_GPU_PASS` markers. This tests Sionna where unavailable in the CPU-only build environment.

**Do not commit before reporting CHPC CPU and GPU logs.** After the acceptance gate, commit with an explicit message and preserve earlier round checkpoints.
