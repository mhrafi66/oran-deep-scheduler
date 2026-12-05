# Simulator fix, step 1b: lost CSI, rank, UE speed and the scheduler's rate estimate

Status: measured on 2026-12-04. Step 1 (`SIMULATOR_STEP1_LINK_ADAPTATION.md`) made link adaptation correct.
A second look at its runs found four places where the world still differed from a real cell, and a critique
of the fixes found a fifth.

## The problems

1. **Lost CSI reports.** 5% of reports are lost per occasion. The gNB then treated the UE as unknown: a
   0.1 bits/RE placeholder rate, a blind DFT beam and MCS 2. Because the buffer-aware PF compares rates, those
   UEs then got up to 9 RBGs at the lowest MCS. 22% of all first transmissions went to them. A real gNB keeps
   using the last report it received.
2. **Rank.** The UE reported whichever of rank 1 and rank 2 had the larger Shannon capacity, so every grant
   was rank 2, including at the cell edge.
3. **Speed.** Every UE moved at 30 km/h, including the 80% that are indoors. 3GPP TR 38.913 (dense urban)
   uses 3 km/h indoors and 30 km/h outdoors (in cars); the Nokia anchor paper uses 3 km/h.
4. **CSI period.** A report every 1 ms (2 slots) is unusually frequent. A 5 ms period (10 slots) is a
   standard CSI-RS periodicity.
5. **The scheduler's rate estimate** (found by the critique). PF ranked UEs and sized grants with the raw CQI
   rate. The MCS actually used is chosen after the OLLA back-off, typically 7-9 dB lower. So PF believed a
   packet fitted into fewer RBGs than it needed, and the rest of the packet waited for later slots.

## What changed

New `RadioFidelity` switches (default off; `legacy()` and `step1()` are unchanged). `realistic()` is now
`step1()` plus all of them:

| Switch | Effect |
|---|---|
| `csi_reuse_last_report` | A lost report keeps the UE's last delivered report (its channel and interference average). The placeholder is used only before a UE's first report. |
| `rank_adaptation='cqi_olla'` | The UE picks the rank with the larger CQI-table rate (`cqi_rank_selection`); the gNB lowers rank 2 to 1 when the SINR after the UE's OLLA back-off makes rank 1 better. |
| `indoor_speed_kmh=3` | Indoor UEs at 3 km/h, outdoor UEs at the protocol speed (30 km/h). No extra random numbers: the drop is unchanged. |
| `olla_scheduler_rates` | The scheduler's per-(UE, RBG) rate = CQI rate after the OLLA back-off at the rank that will be sent. |

Use a CSI report period of 10 TTIs and an age of 4 TTIs (`TemporalProtocol(report_period=10, report_age=4)`,
or `REPORT_PERIOD=10 REPORT_AGE=4` for `scripts/diagnostics/link_fidelity_diag.py`).

## Results

21 cells × 20 UEs, buffer-aware PF, 300 TTIs of traffic (128-byte packets, deadlines 4/2/1 ms), window
TTIs 100-299. Drop 1 shown; drop 2 agrees to within a point.

| Setting | Grants without CSI | Rank 2 | OLLA back-off | First-tx BLER | On time (4 / 2 / 1 ms classes) |
|---|---|---|---|---|---|
| Step 1 (30 km/h, CSI 1 ms) | 22% | 100% | 8.6 dB | 0.140 | 74.6% (93 / 82 / 44) |
| + speed mix, CSI 5 ms, report reuse, rank rule | 0% | 100% | 7.1 dB | 0.069 | 79.3% (94 / 85 / 55) |
| + OLLA-corrected scheduler rates (= `realistic()`) | 0% | 98% | 8.3 dB | 0.054 | 91.7% (96 / 91 / 88) |
| Reference: report reuse, every UE forced to rank 1 | 0% | 0% | 3.3 dB | 0.048 | 92.2% (99 / 94 / 82) |

On all 7 drops with report reuse, no first transmission lacked CSI and on-time bytes were 77-81%.

What this shows:
- **Report reuse** removes the "unknown UE" grants entirely.
- **The rank rule rarely changes anything.** With a 192-antenna base station both eigen-beams are strong, so
  rank 2 has the higher CQI rate for almost every UE even after the OLLA back-off. The rule is still the
  correct behaviour and is kept.
- **The OLLA-corrected rate estimate is the largest gain**: the 1 ms class goes from 55% to 88% on time.
  The forced rank-1 reference reaches the same on-time level for a related reason: its CSI is far more
  accurate (3 dB back-off instead of 7-8 dB), so the raw CQI already sizes grants correctly. Rank 2 still
  carries more bits per RBG, which matters under heavier traffic (step 2).
- **BLER is below the 10% target in 300-TTI runs** because OLLA's start-up back-off overshoots and then
  recovers at 0.11 dB per ACK (BLER rises from ~0.05 at TTI 150 to ~0.09 at TTI 270). Long runs with a
  warm-up (step 2) measure the steady state.

## Reproduce

```bash
PY=~/miniconda3/envs/oran_scheduler/bin/python
USERS=20 INJECTION=300 PF_BUFFER_AWARE=1 SPEED_KMH=30 REPORT_PERIOD=10 REPORT_AGE=4 FIDELITY=realistic DROP=1 \
  $PY scripts/diagnostics/link_fidelity_diag.py . 21 1 out.json
```
Each run's rows include `csi_age` (TTIs since the report the grant used; -1 = no report yet).
