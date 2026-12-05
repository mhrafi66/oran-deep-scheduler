# Simulator fix, step 1: realistic link adaptation

Status: validated on 2026-12-04. This note records what was wrong, what changed, and the numbers that show it
now behaves like a real 5G cell.

## The problem

The Phase IV temporal world chose the modulation and coding scheme (MCS) from a predicted SINR that was far too
optimistic. With the PF scheduler on 21 cells, the median prediction was 54 dB against 12 dB actually received.
As a result 84% of transmissions failed and only 0.9% of bytes arrived before their deadline. Four causes:

1. The CSI report and the gNB's SINR prediction ignored inter-cell interference.
2. The receiver had no noise figure, and the 44 dBm gNB power was squeezed into the 18-PRB reduced band.
3. There was no outer-loop link adaptation (OLLA) to correct the remaining bias.
4. About half of the UEs were served by a cell that was not their strongest one.

## What changed

All fixes are switches in `simulator/phase4_radio_fidelity.py::RadioFidelity`. `RadioFidelity.legacy()` (the
default) reproduces the old behaviour bit for bit. `RadioFidelity.step1()` turns everything below on (until step 1b this
was called `realistic()`; `realistic()` now also includes step 1b, see `SIMULATOR_STEP1B_CSI_RANK_MOBILITY.md`):

| Switch | Effect |
|---|---|
| `interference_aware_csi`, `interference_measurement='scheduled'` | The UE measures the interference the neighbour cells actually transmitted at the CSI occasion (CSI-IM). It matches the decoder's interference to 1e-7. |
| `interference_filter=0.2` | Per-UE running average of that measurement, because neighbour load is bursty from TTI to TTI. |
| `cqi_3gpp_table` | Reports are quantized to the TS 38.214 CQI table 2. |
| `full_carrier_psd`, `noise_figure_db=9`, `data_re_per_prb=144` | 44 dBm spread over 273 PRBs, a 9 dB UE noise figure, realistic PDSCH resource elements. |
| `olla`, `olla_fast_start_step_db=3`, `olla_cell_prior` | Per-UE OLLA (1 dB per NACK, 0.11 dB per ACK, i.e. a 10% BLER target). It takes 3 dB steps until a UE's first ACK, and new UEs start from their cell's mean offset. |
| `strongest_cell_association` | Each cell serves UEs whose strongest received cell it is (3GPP RSRP-style attachment). |
| `background_load` | In runs with fewer than 21 active cells, the other sectors transmit at full load, so small runs still see a realistic interference level. |

The PF baseline can also allocate by buffer (`reported_su_pf_allocation(..., data_re_per_rbg=...)`). It then
gives a UE only the RBGs its queued bytes need, so more UEs transmit and OLLA gets more feedback.

## Results

Settings: 21 cells × 20 UEs, PF with buffer-aware allocation, 300 TTIs of traffic.

| | Before | After (mean of 7 drops) |
|---|---|---|
| First-transmission BLER, last 50 TTIs | 0.84 | **0.110** (range 0.099–0.129) |
| Bytes delivered on time | 0.9% | **75.6%** (range 73.4–77.3%) |
| Median SINR over-estimate before OLLA | +42 dB | +2.2 to +2.8 dB |
| Median SINR at decode | 11.6 dB | 15.9–16.7 dB |

OLLA converges within about 60 TTIs. It then stays at 10–13% BLER for the rest of the 300-TTI run, with no drift.

**Calibration against 3GPP Dense Urban eMBB configuration A** (arXiv 2205.03278, Figures 10 and 11). The SINR
at decode, which includes our beamforming, matches the 3GPP companies' geometry curve from the 25th to the 95th
percentile (median 15.6–16.7 dB against 16 dB).

Known gaps:
- Coupling gain is about 6 dB low, because all UEs are at 1.5 m instead of on indoor floors.
- The worst 5% of SINR samples at decode are lower than the 3GPP geometry. These come from bursty beamformed
  interference.

## Reproduce

```bash
PY=~/miniconda3/envs/oran_scheduler/bin/python
# one drop (DROP selects the random layout and traffic)
USERS=20 INJECTION=300 PF_BUFFER_AWARE=1 FIDELITY=realistic DROP=1 \
  $PY scripts/diagnostics/link_fidelity_diag.py . 21 1 out.json
$PY scripts/diagnostics/step1_pass_test.py out.json        # last-50-TTI BLER, pass band 0.10-0.15
$PY scripts/diagnostics/calibrate_geometry.py geom.json     # coupling gain / geometry CDFs
```

To run several drops at once, describe them in a JSON batch and use `scripts/diagnostics/run_parallel.py`. It
sizes the number of concurrent runs from the free GPU memory and CPU cores and gives each run a fair share of
CPU threads. When runs share a GPU it also starts NVIDIA MPS, so the same batch file uses a small or a large GPU
fully.
