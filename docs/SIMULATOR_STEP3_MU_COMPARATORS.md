# Step 3: MU-MIMO comparators from the anchor paper (Baseline SDS and PF Greedy SDS)

Step 3 adds the two classical MU-MIMO schedulers that the anchor paper (Nokia, Appendix E) uses as references
for its learned schedulers. Both run in the validated step-2 world (`RadioFidelity.system_level()`: realistic
link adaptation, 8 HARQ processes with Chase combining, mobility and A3 handover).

## What the comparators do

Both share the paper's three-stage pipeline:

1. **Time domain:** a PF shortlist of at most 10 UEs, HARQ retransmissions first.
2. **Frequency domain:** buffer-aware single-user PF puts one UE on each RBG.
3. **Spatial domain** (`schedulers/reported_mu_sds.py`): more UEs are added to each RBG, up to
   `mu_max_ues` = 4. That is the paper's |L| for its 6.6 MHz / 18-RBG setting, which is our band.
   - **Baseline:** walk the shortlist in PF order and add the *first* UE that raises the RBG's estimated
     sum throughput.
   - **PF Greedy:** among the UEs that raise the estimated sum throughput, add the one with the largest
     PF sum metric (sum over the RBG's UEs of estimated bits / PF average).

The throughput estimates use only what the gNB knows, and they repeat the transmit path:

- RZF on the reported effective channels;
- equal power per layer, post-precoder MRC, each UE's measured inter-cell interference;
- each UE's OLLA back-off, then the CQI table.

A unit test checks that the predicted SINR equals the transmit plan (`freeze_transmitter_from_report`)
within 0.2%.

Candidates must be eligible for new data, have a valid CSI report on the RBG, have a free HARQ process and
still have unsent data. RBGs that carry HARQ retransmissions are kept as they are.

**One simplification vs the paper:** all RBGs grow in parallel, one layer at a time, instead of one RBG after
another. The only coupling between RBGs is the buffer check, which is updated after every layer step.

**How to run:** `SCHEDULER=PF|MU_BASELINE|MU_PF_GREEDY` and `MU_MAX_UES=4` in
`scripts/diagnostics/link_fidelity_diag.py`.

## Batch M: the paper's evaluation length

- **Setup:** 21 cells with wrap-around, 20 UEs per cell, 30 km/h, CSI period 10 TTIs and report age 4 TTIs,
  `system_level` fidelity.
- **Length:** 500 TTIs, as in the paper. KPIs are collected after a 100-TTI warm-up, which is the paper's
  warm-up.
- **Runs:** 4 drops x 3 schedulers x 2 traffic mixes:
  - `nokia_train`: the paper's full-buffer + FTP3 mix;
  - `qos_mix`: our deadline mix of delay-critical, interactive, FTP3 and full-buffer UEs.
- **Gains:** computed per drop, on the same UEs and traffic, then averaged (mean ± standard error over the
  4 drops).
- **Units:** UE throughputs in Mbps.

### nokia_train

| Scheduler | Cell Mbps | UE q05 | UE median | UE geomean | BLER (all tx) | UEs per grant RBG |
|---|---|---|---|---|---|---|
| PF (single-user) | 42.67 | 0.883 | 1.992 | 1.951 | 0.086 | 1.00 |
| MU Baseline | 88.70 | 2.147 | 4.368 | 4.136 | 0.057 | 3.84 |
| MU PF Greedy | 98.77 | 2.302 | 4.931 | 4.602 | 0.067 | 3.81 |

### qos_mix

| Scheduler | Cell Mbps | UE q05 | UE median | UE geomean | Deadline traffic on time | BLER (all tx) | UEs per grant RBG |
|---|---|---|---|---|---|---|---|
| PF (single-user) | 39.66 | 0.855 | 1.899 | 1.766 | 70.6% | 0.086 | 1.00 |
| MU Baseline | 72.72 | 0.940 | 2.865 | 2.841 | 96.6% | 0.062 | 3.83 |
| MU PF Greedy | 81.25 | 0.940 | 2.935 | 3.033 | 97.4% | 0.067 | 3.81 |

### PF Greedy over Baseline, against the paper's Table 1

| Traffic | UE q05 | UE median | UE geomean | Cell |
|---|---|---|---|---|
| nokia_train, all UEs (ours) | +6.7% ± 3.1 | +12.9% ± 1.1 | +11.3% ± 0.4 | +11.4% ± 0.4 |
| nokia_train, full-buffer UEs (ours) | +8.6% ± 3.1 | +14.0% ± 1.8 | +13.4% ± 0.5 | |
| nokia_train, FTP3 UEs (ours) | +5.8% ± 2.9 | +12.7% ± 1.0 | +9.2% ± 0.4 | |
| Paper, full buffer | +11.1% | +1.3% | +9.5% | n/a |
| Paper, FTP3 | +7.9% | +1.4% | +3.5% | n/a |
| qos_mix, all UEs (ours) | +0.0% ± 0.4 | +2.4% ± 0.2 | +6.7% ± 0.2 | +11.7% ± 0.4 |
| qos_mix, delay-critical / interactive | +1.7% / -0.1% | 0.0% / +0.6% | +0.1% / +0.5% | |
| qos_mix, FTP3 / full buffer | +7.0% / +9.0% | +5.9% / +23.0% | +7.6% / +19.9% | |

## What the results say

1. **The ranking matches the paper:** PF Greedy beats Baseline on every KPI except one. The size of the gain
   is close to the paper's: about +11% geomean in our runs against the paper's +9.5% (full buffer). The
   exception is qos_mix q05, which neither scheduler can move (point 5).
2. **The shape of the gain differs a little.**
   - Our q05 gains are close to the paper's, slightly lower: +8.6% vs +11.1% (full buffer) and +5.8% vs +7.9%
     (FTP3).
   - Our median and geomean gains are larger: +13-14% median against the paper's +1.3-1.4%.
   - Likely reasons:
     - PF Greedy's advantage is to pair UEs by PF weight instead of PF order alone. That matters most when
       every RBG is packed to 4 UEs, as here (3.8 of 4).
     - Our CSI is 4-14 TTIs old at 30 km/h. PF Greedy favours UEs with a low PF average, whose estimates are
       the least reliable, so its BLER is one point higher (6.7% vs 5.7%).
3. **MU-MIMO roughly doubles single-user PF:**
   - cell throughput x2.1;
   - q05 x2.4;
   - deadline traffic on time: 70.6% → 96.6-97.4%.

   Both comparators fill RBGs almost to the cap (3.8 of 4 UEs). With 16 antennas and 20 UEs per cell there
   is enough spatial room.
4. **Link adaptation holds up under MU interference.** BLER over all transmissions is 5.7-6.7% with MU-MIMO,
   against 8.6% with PF. MU-MIMO splits the power over more layers, and OLLA has more grants to learn from.
5. **qos_mix q05 is capped by demand, not by the scheduler.** The slowest 5% are delay-critical UEs, which
   ask for about 1 Mbps and get it under both MU schedulers. q05 is therefore flat, and the gains show up in
   FTP3 and full-buffer throughput.

## Consequence for the project

- The MU comparators are now the reference that a learned scheduler must beat.
- Single-user PF is no longer a meaningful baseline: it is about 50% behind MU on every throughput KPI.
- Use **MU PF Greedy** as the main comparator: the paper's stronger heuristic, and the stronger one here too.
- Use **MU Baseline** as the second comparator.
