# deadline_v1: results of the comparator schedulers

These are the comparator results under the frozen spec `docs/EVALUATION_SPEC_DEADLINE_TRAFFIC.md` (commit
55e7205). The spec was not changed after the freeze.

**Runs:** 6 schedulers x 4 loads (N_XR = 2, 4, 6, 8 XR UEs per cell) x 4 evaluation drops. Each run is 21
cells, 20 UEs per cell, 100 TTIs of warm-up, then 1,000 measured TTIs.

**Learned comparators:** both were retrained on this traffic (drop 100, N_XR = 4, 2,000 TTIs, 3 seeds). The
seed was chosen on validation drop 101 by the spec's rule:

- 1LDS-DSACD: seed 0. All three seeds score 0% XR satisfied, so the tie was broken by best-effort geomean.
- 2LDS-SACD: seed 1, with 14.3% XR satisfied on the validation drop.

Analysis script: `scripts/diagnostics/analyse_deadline_v1.py`.

## Primary metric: share of XR UEs satisfied

A UE is satisfied if at least 99% of its frames arrive within 15 ms (TR 38.838). The pooled share over the
4 drops is shown, with the share of XR frames on time in brackets.

| Scheduler | N_XR = 2 | 4 | 6 | 8 | Best-effort geomean (Mbps, N_XR 2 -> 8) |
|---|---|---|---|---|---|
| PF (single-user) | 0.0% (0%) | 0.0% (0%) | 0.0% (0%) | 0.0% (0%) | 3.03 -> 3.37 |
| MU Baseline | 0.6% (18%) | 0.3% (21%) | 1.6% (25%) | 2.7% (29%) | 5.86 -> 6.32 |
| MU PF Greedy | 10.1% (36%) | 11.9% (36%) | 13.7% (38%) | 13.5% (40%) | 6.48 -> 7.01 |
| **MU M-LWDF** (deadline-aware) | **29.2%** (56%) | **25.0%** (54%) | **22.6%** (52%) | **18.6%** (49%) | 5.60 -> 5.22 |
| 1LDS-DSACD | 0.0% (5%) | 0.0% (6%) | 0.0% (8%) | 0.0% (11%) | 5.24 -> 6.38 |
| 2LDS-SACD | 12.5% (39%) | 13.7% (39%) | 13.7% (42%) | 15.0% (43%) | **6.79 -> 7.88** |

**Other flows:**

- 5QI 82 packets on time: 98.6–99.9% for every scheduler (99.9% for M-LWDF).
- Voice: every voice UE is satisfied, under every scheduler.
- No packet was left unresolved in any run.

**XR capacity** (the largest N_XR with at least 90% of XR UEs satisfied): below 2 for every scheduler.

## What it says

1. **XR is the hard part, and no comparator handles it.**
   - The best is the deadline-aware MU M-LWDF. It still satisfies at most 29% of XR UEs, and it gets there
     by giving up 5–17% of best-effort geomean against MU Baseline.
   - The best on best-effort throughput is 2LDS-SACD, but it satisfies only 13–15% of XR UEs.
   - So no comparator is good on both. That gap is where a deadline-aware learned scheduler has room to win.
2. **Why even 2 XR UEs per cell are hard in an 18-PRB band.** This is a property of the spec's band, not of
   any scheduler. Each cell has about 18 x 156 = 2,800 data REs per TTI.
   - A frame (16.7 kB = 133 kbit on average) must arrive within 30 TTIs. That is 4.4 kbit per TTI.
   - Using the whole band every TTI, that takes 1.6 bit/RE on one layer, or 0.8 bit/RE on two layers.
   - The classical pipeline gives a new UE at most 9 of the 18 RBGs, which doubles those figures.
   - So cell-edge XR UEs cannot meet 99% under any scheduler, and the 90%-satisfied capacity is out of
     reach.
   - The satisfied fraction still separates the schedulers clearly (0% to 29%). It is therefore the
     comparison metric, as section 6 of the spec defines.
3. **Why XR success rises with N_XR for the PF-based schedulers.** The load points are nested: each step up
   turns full-buffer and FTP3 UEs into XR UEs.
   - A PF scheduler shares the cell evenly. Fewer full-buffer competitors leave more room for each XR UE.
   - Only M-LWDF, which ranks XR first, shows the expected fall as XR load grows.
4. **1LDS-DSACD satisfies no XR UE.** Its reward (the PF-sum increment) carries no deadline signal. Its
   learned policy spreads RBGs thin, which suits small packets but never finishes a 16.7 kB frame in time.

## The bar for our model (section-6 win rule)

To beat a scheduler at a load point, our model needs, in all 4 drops:

- a higher XR satisfied share (by more than 2 standard errors) or a higher 5QI 82 on-time share;
- a best-effort geomean no more than 5% below that scheduler's.

| To beat | XR satisfied must exceed | Best-effort geomean must be at least |
|---|---|---|
| MU M-LWDF | 18.6–29.2% | 4.96–5.32 Mbps |
| 2LDS-SACD | 12.5–15.0% | 6.45–7.49 Mbps |

**The headline target:** beat M-LWDF on XR while keeping 2LDS-SACD-level best-effort throughput.
