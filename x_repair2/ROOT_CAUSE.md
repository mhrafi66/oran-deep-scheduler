# Architecture X — why native PPO does not learn, and what changes with physically attributed credit (CPU)

Source under test: a5fb4e9c…1b86 (previous repair) and this source (fingerprint in `SOURCE_SHA256`). The experiments run on
the canonical temporal X protocol: 2 active cells in the 21-cell frame, 12 UEs, 18 RBGs, 16 physical TTIs, 128-byte
packets, cold-start duals 0.1, and the canonical CPU initial actor. All are CPU runs; none is CUDA evidence. Scripts are in
`x_repair2/tools/` and outputs in `x_repair2/evidence/`.

## 1. The causal chain, measured link by link (E6, E7: 12 on-policy cohorts of the initial actor)

| Link | Measurement | Consequence |
|---|---|---|
| Physical outcome → reward | ~15 timely packets per cohort (10–18); reward is credited only when a whole 128-byte packet is ACKed in time | the return is a sparse sum of quantized events |
| Reward → Lagrangian | per-cell step = action part (timely and failed terms) + exogenous offered-demand terms; decomposition exact to 1e-18 | the exogenous terms add noise (6% of return variance) that no action can change |
| Allocation → first ACK | allocation at TTI t vs timely bytes of the same UE in record t+k: corr 0.35 at k=1, 0.27 at k=3 (HARQ retransmission), ≈0 at k=0, 2, 4 | the outcome of a TTI's transmissions is observable one record later (ack_delay − 1) |
| Return → GAE target | γ=1, λ=0.95 over a 16-TTI cohort: the target is essentially the remaining world return | the target for early TTIs is large and for late TTIs small, whatever was done |
| Target → critic | the X critic (`XPhysicalPrefixValue`, zero heads, /1024 loss scale) outputs exactly 0.0 at start; over 6 native cohorts its frozen values grow only to ~1e-3, against targets of ~1e-2 | the baseline is absent for the whole bounded run |
| Critic → advantage | advantage = (G_t − 0)/std; not centered: mean 1.40, sd 1.22; **72% of its variance is explained by the TTI index alone** | every decision of a TTI, in both cells, is reinforced in proportion to the time remaining |
| Advantage → decisions | the same scalar goes to ~41 goal, ~31 bundle and ~589 per-band residual decisions per cohort | no decision is distinguished from any other of its TTI |
| Decisions → gradient | per-cohort gradients across 12 independent cohorts: mean cosine +0.12, per-cohort signal-to-noise +0.07, sign-flip p = 0.063 | weak agreement, and (next row) biased |
| Gradient → STOP margins | the per-cohort update direction raises the greedy residual STOP margin in **10/12** cohorts (mean cosine with the margin gradient +0.32); goal STOP 6/12 | native updates are systematically pushed toward residual STOP |
| Margins → greedy delivery | one pooled native update on the 12 cohorts turns 22% of stage-0 residual decisions to STOP; greedy timely bytes on 6 held-out cohorts drop 44–63% (total −56%) | the collapse mechanism: tiny initial margins (−0.015 residual, +0.005 goal) crossed in a biased direction |

Centering the native return by TTI index (leave-one-out over cohorts at the same TTI) cuts the STOP bias to 7/12. The
remaining agreement is about zero (mean cosine −0.007). The systematic part of native's agreement is therefore the
time-to-go structure acting on the shared STOP pathway, not a physical learning signal.

## 2. What single decisions do physically (E9: 70 matched counterfactuals with common random numbers)

The world is copied before TTI t. Cell c's decisions at t are replaced by one variant, and every later decision follows
the same sampled policy with the same generator seeds. Channels, arrivals and the per-(cell, TTI) link-abstraction RNG
are identical. The factual replay reproduced the original cohort exactly in all 18 matched states. One engineering
point: the TemporalRadio holds world-time report state (report, rates, valid, report_key), and policy_step reads it
directly, so that state must be saved and restored with every world copy. Sharing it naively breaks replay identity.

| Variant (cell c, TTI t ∈ {1, 3, 5}, 3 cohorts) | n | nonzero effect on the cell's timely bytes (rest of cohort) | mean Δ (bytes) | other cell changed |
|---|---|---|---|---|
| STOP instead of the last UE on a band (`band_drop`) | 34 | 5 (2 +, 3 −) | −11.3 | 0 |
| one more UE on a band the policy stopped (`band_add`) | 34 | 4 (2 +, 2 −) | −3.8 | 0 |
| actor's best goal + bundle instead of round-0 goal STOP | 2 | 1 (+128) | +64 | 0 |

The answers to the four questions:
1. **Valuable goal vs STOP.** The physical difference exists but is rare and quantized (+128 bytes in 1 of 2 states).
2. **One more RBG–UE pair vs ending allocation.** In 85–88% of matched states the remaining cohort's timely delivery is
   bit-identical either way; otherwise it moves by ±128–256 bytes, with either sign.
3. **Completing vs not completing a packet.** A decision matters only when it tips a whole-packet completion before the
   deadline. The ledger shows exactly which UE gained or lost a packet. Partial byte progress earns nothing.
4. **Beneficial vs harmful under the same state.** Both signs occur for the same variant type, and no single-decision
   change touched the other cell.

A per-TTI scalar applied to ~600 decisions cannot separate these effects. A typical single-decision effect is
E|Δ| ≈ 24 bytes, against cohort-to-cohort spreads of hundreds of bytes in the cell's return.

## 3. Credit-assignment rules tested on the same 12 cohorts (E7, E7b–E7f)

Per-decision advantages, per-cohort first-epoch gradients (ratio 1, no entropy; entropy does not change any result), and
leave-one-out baselines at the same (TTI, cell[, UE]) over the other cohorts:

| Rule | mean cos | sign-flip p (12) | SNR/cohort | updates toward residual STOP | verdict |
|---|---|---|---|---|---|
| native (world GAE, critic 0) | +0.12 | 0.063 | 0.07 | 10/12 | biased toward STOP |
| world return centered by TTI | −0.01 | 0.41 | 0.00 | 7/12 | no signal |
| cell return from t (action part) | +0.02 | 0.29 | 0.00 | 6/12 | no signal |
| **cell immediate (first-ACK record of t)** | **+0.10** | **0.054** | **0.16** | **3/12** | weak signal, no STOP bias — **chosen** |
| cell HARQ window (t+1, t+3, t+5) | +0.06 | 0.11 | 0.19 | 5/12 | not better |
| per-UE, band team credit | −0.01 | 0.43 | −0.03 | 5/12 | no signal |
| per-UE, STOP = Σ band users' returns | +0.51 | 0.0015 | 0.75 | 11/12 | consistent but biased |
| same, HARQ window | +0.81 | 0.0005 | 1.59 | 12/12 | consistent but biased |
| per-UE, STOP credited 0 | +0.05 | 0.17 | 0.03 | 4/12 | no signal |

The most consistent rules are the most biased. If a STOP decision is credited with the sum of its band users' returns
and a pick with one user's return, the alternatives at one decision are not on one scale. The gradient then
systematically favours STOP, every cohort agrees, and the evidence gate would open (51–100% of 6-cohort blocks, against
24% for native and 10% for cell-immediate). Directional agreement is necessary for a learning signal but does not
certify one.

**Power of the 6-cohort gate (E7e).** At the measured per-cohort SNR of cell-immediate credit (0.16), the sign-flip test
at α = 0.05 opens in 10% of 6-cohort blocks, 17% at 8 and 27% at 10. The previous repair's "no update" outcome was
mostly a lack of statistical power at a weak but nonzero signal, with native agreement itself being largely bias.

## 4. Chosen intervention and its limits

`cell_immediate` credit (src/oran_scheduler/rl/portfolio/x_credit.py):
- Every genuine decision of cell c at TTI t receives the action-dependent Lagrangian reward of cell c in the record
  where TTI t's transport blocks are first acknowledged, minus the mean of the same quantity at the same (TTI, cell)
  over the other cohorts of the block (or over the previous 5 cohorts).
- All alternatives at every decision share that credit, so there is no scale bias.
- Nothing is predicted, no future channel information is used, and no actor input changes.
- It feeds the unchanged native PPO, trust guards and evidence gate.

The bias it accepts is myopia: effects beyond the first ACK barrier, such as HARQ retransmissions and later deadline
consequences, are not credited. E9 supports this: of the 10 single-decision changes that changed anything, 8 changed the first-ACK record.

What the intervention cannot do, by the structure of X's initial greedy policy:
- The initial greedy construction puts every legal UE on every open band and chooses goal STOP. Its allocation is
  therefore the maximum co-scheduling allowed, whatever the order of picks.
- The physically real aggregate signal ("more allocation → more acknowledged bytes", which is why cell-immediate updates
  point away from STOP) cannot make that greedy policy allocate more.
- A greedy improvement must come from selective STOP or useful goals, whose single-decision effects are rare, ±128-byte
  events (section 2).
- Every single update's noise component flips some tiny-margin greedy decisions toward STOP. One pooled update degraded
  greedy delivery on held-out cohorts for every rule tested (E8; REPORT.md).

## 5. Closed-loop causal test (ablations A–D, 3 replicates × 18 cohorts, REPORT.md)

- **A vs C isolates credit.** Both use native PPO every cohort with 17–18 accepted updates and similar parameter
  movement. A's sampled delivery does not improve (≤ +0.65 pp, 2/3 replicates ≤ 0 on every split) and its greedy
  delivery collapses in 2 of 3 replicates (−7 to −20 pp). C's sampled delivery improves in 3/3 replicates on 3/3 splits
  (+1.5 to +4.6 pp; 95% intervals exclude 0 on pilot and confirmation), with the same assignment and ACK counts as the
  initial actor and more packets completed before their deadlines.
- **C vs D isolates update frequency.** With the same credit, 3 pooled updates (D) are too few to move the sampled
  policy within 18 cohorts.
- **B shows the gate certifies consistency, not correctness.** In 2 of 3 replicates the gate opened on native
  directions. One opening cost 17–25 pp of greedy delivery.
- **What is shown and what is not.** Credit assignment is shown to be a necessary ingredient for learning in X at this
  scale. It is not shown to be sufficient for greedy improvement on every predeclared split: C's greedy gain is
  positive on pilot and confirmation in all replicates but −1.47 pp on the historical fresh split in 2 of 3.
