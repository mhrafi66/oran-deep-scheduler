# Pass 1: behaviour-preserving inference optimization, one cell / one TTI. Results, 2026-12-01 (notch447)

## Scope and method

- **Hardware:** notch447, NVIDIA RTX 6000 Ada Generation (driver 580.178.04), Intel Xeon Platinum 8462Y+, torch 2.13.0+cu126. The node can be preempted by its owner.
- **Fixture:** C1 cell 0 from the full 21-active-cell world (40 UEs, 18 RBGs, batch 1).
  - 32 unique slots: 26 busy / 6 empty (X-C @1,024: 19 / 13). 7 slots carry HARQ retransmissions.
  - 30 timed repetitions per slot per timer (960 samples), plus 3 warm-up calls.
  - Location: `/scratch/general/vast/u1472438/c1_fixtures/`.
- **Checkpoints:** the same as the C1 RTX rerun.
  - R @304 TTI (a6000 run, cohort 19); W @512 (cohort 32); T @224 (cohort 14).
  - X-C @256 and @1,024 (A800 run milestones); X-A @1,024 (RTX run, final).
  - S pilot D3b-R1, using its native categorical-argmax decoder.
- **Endpoints:**
  - **A, pure actor:** device-resident prepared inputs → complete decoded decision, including every internal round.
  - **B, one-cell scheduler:** host observation → native validated DownlinkSchedulingDecision (C1 contract). B includes the shortlist ranking, transfers, feature construction, the actor, the HARQ merge and the validity checks. It excludes grant construction, Sionna and training.
- **Timing:** synchronized wall clock (CUDA events agree), no profiling instrumentation in headline runs. Repeated observations cannot hit a cached decision: no decision cache exists, and every call recomputes from inputs.

## Implementations

1. **reference:** the campaign tree's native actor and native bridge (the C1 path).
2. **fast:** the existing optimization tree's eager fast actor.
3. **graph:** fast actor plus the existing full-decision CUDA-graph runner. It enters B through a weight-sharing subclass, so the native act_portfolio_world and its type checks are unchanged.
4. **NEW host-state B:** the host-resident cell state goes to the native act_portfolio_world, which gathers the 10-candidate observation and transfers only that. This replaces C1's per-field copy of the whole 40-UE state; the 18×40×40×4 pair tensor alone is about 460 KB.
5. **NEW fast bridge** (`bench/fast_bridge.py`): an exact transcription of `bridge_r_action`.
   - Same checks, same order of rules, same error messages, same returned objects.
   - The small tensors the checks read element by element are snapshotted to the host in ONE batched transfer.
   - The identical integer/boolean logic runs on the host, and the validated allocation is copied back to the GPU once.
   - Everything after the validated decision, i.e. grant construction, is the unchanged native code.

## Verification, every optimized row against the reference on all 32 slots

- Decision parity, A allocation: 32/32.
- Decision parity, B validated allocation: 32/32.
- Bitwise score parity (raw log-probs, masks, actions, goal/bundle actions): 32/32.
- Graph replays exactly as expected: R/W/S 1 per call, X 2, T 3. Fallbacks: 0.
- Fast-path guard active at timing.
- Fast bridge used on all 1,088 B calls per run.
- **Fast-bridge rejection test** (`results/fast_bridge_equivalence.json`): **98/98 identical outcomes**, i.e. the same exception type and message, or the same allocation, ids, dtype and device.
  - Unmodified slots: 32/32.
  - New data on a HARQ RBG: 7/7.
  - Ineligible UE: 7/7.
  - Duplicate UE on one RBG: 26/26.
  - Trace/allocation mismatch: 26/26.
  - Not exercised: an unavailable non-HARQ RBG (no fixture slot had one).
- Error ordering differs only for inputs with several simultaneous faults, where the shape check now runs before the edge-mask check.
- **Not done:** closed-loop paired episode validation. The evidence is the 32-slot fixture plus the corruption test.

## Results, p50 ms per cell per TTI (p99 in parentheses)

| Arm | A reference | A existing graph | B reference | B existing graph | **B best (graph + host-state + fast bridge)** | B speedup |
|---|---|---|---|---|---|---|
| R @304 | 11.18 | **1.60** (1.70) | 18.57 | 9.04 | **3.89** (4.01) | **4.8×** |
| W @512 | 60.37 | **2.62** (2.72) | 67.90 | 10.32 | **5.08** (5.21) | **13.4×** |
| T @224 | 14.98 | **1.54** (1.71) | 23.23 | 8.96 | **4.81** (4.96) | **4.8×** |
| X-C @256 | 15.42 | **2.76** (2.83) | 24.99 | 12.43 | **6.25** (6.40) | **4.0×** |
| X-C @1,024 | 39.28 | **14.26** (15.65) | 45.24 | 20.76 | **17.47** (18.89) | **2.6×** |
| X-A @1,024 | 15.72 | **2.76** (2.82) | 25.40 | 12.45 | **6.24** (6.51) | **4.1×** |
| S pilot | 25.51 | **3.54** (3.62) | 34.01 | 12.33 | **6.08** (6.22) | **5.6×** |

- **A:** the best verified actor is the existing CUDA-graph runner; this pass added nothing to the actor itself. A speedups: R 7.0×, W 23×, T 9.7×, X-C@256 5.6×, X-C@1,024 2.75×, X-A 5.7×, S 7.2×.
- **Cold start:** graph capture 0.27–0.40 s and 64–97 MiB, once per process and checkpoint.

**X-C @1,024 A by actual goal-round count (p50 ms)**

| Goal rounds | Slots | Reference | Graph |
|---|---|---|---|
| 0 | 8 | 14.6 | 2.8 |
| 3 | 1 | 34.9 | 11.9 |
| 4 | 23 | 39.8 | 14.5 |

## What the best B still spends (instrumented attribution, `results/*_attrib_fb.json`, median ms)

| Stage | R @304 | W @512 | X-C @1,024 |
|---|---|---|---|
| actor (graph) | 1.68 | 2.62 | 14.17 |
| bridge (fast) | 1.48 | 1.74 | 1.45 |
| from_phase4 | 0.46 | 0.47 | 0.46 |
| X aux | — | — | 0.94 |
| shortlist + Python | 0.38 | 0.39 | 0.45 |
| total | 4.00 | 5.22 | 17.48 |

Of the bridge's 1.45–1.74 ms, 0.46 ms is the native RObservation.validate, which still reads device values one at a time.

## Dependent work versus removable overhead

**Fundamentally sequential** (a later choice uses an earlier allocation or mask): this is model structure, so cutting it is a Pass 2 question.

- **R:** 8 causally ordered stages. Each stage's legality mask depends on the previous stages' picks; about 840 tiny kernels. The earlier report measured an exact-kernel floor of about 1.28 ms.
- **T:** the subset selector runs first, then R's 8 dependent stages.
- **X:** goal rounds are sequential. Each goal → bundle → commit changes the masks for the next. The residual ADD/STOP rounds then depend on the committed bundles.
- **S:** sequential conditional heads.
- **W:** the one largely parallel arm. Groups are scored together, with only a light dependent step at the end.

**Still removable without changing behaviour** (engineering, not yet done):

1. **X goal rounds run eagerly** inside the existing runner, at about 3 ms per round (11.7 ms of X-C @1,024's 14.2 ms). Capturing each round as its own replayable graph, keeping the round-to-round dependency, could cut that substantially. This is the largest remaining removable cost.
2. **Native RObservation.validate:** 0.46 ms of per-element device reads. It could be checked on a single host snapshot, the same exact technique as the fast bridge.
3. **from_phase4 and X aux construction:** 0.5–0.9 ms. Small gathers and normalizations could be fused or done on the host before one transfer.
4. **Python glue:** about 0.3–0.4 ms.

**Not investigated this pass:** custom Triton/C++ kernels, CPU-only execution paths for the new B pipeline, and cross-RBG parallelism inside R/T stages.

## Files

- Harness: `bench/pass1_timer.py` (impl reference / fast / graph; `--b-state host`; `--fast-bridge`).
- Parity: `bench/parity.py`.
- Fast bridge: `bench/fast_bridge.py`; its test: `bench/test_fast_bridge.py`.
- Attribution: `bench/b_attrib.py`.
- Per-run JSON: `results/<ARM>_{reference,fast,graph,graph_host,graph_host_fb}.json`.

## Resume

```bash
cd ~/ORAN_Pass1_Inference_20261201/bench
./run_fb.sh                                          # best B variant for W/T/X/S (R command is in the runs.log history)
python parity.py R_0304                              # parity table per arm
python test_fast_bridge.py ../results/fast_bridge_equivalence.json
```
