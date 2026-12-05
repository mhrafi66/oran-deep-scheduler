# Simulator step 2: system-level realism

Step 1 made the link level right (link adaptation, CSI, rank). Step 2 turns the Phase IV temporal world into a
system-level simulator. Its results can then be reported with the KPIs of the Nokia anchor paper (UE throughput:
5th percentile, median, geometric mean).

Each feature has its own switch. All switches are off by default, so earlier runs replay bit for bit.

## Settings used in the step-2 runs
- 21 cells (7 sites × 3 sectors, wrap-around), 20 UEs per cell.
- 18 PRBs / 18 RBGs, 0.5 ms TTI.
- `RadioFidelity.realistic()`.
- CSI period 10 TTIs, report age 4 TTIs.
- Buffer-aware SU-PF.
- Outdoor UEs at 30 km/h, indoor UEs at 3 km/h.

## 2a. Long runs, warm-up, Nokia KPIs
`scripts/diagnostics/link_fidelity_diag.py` takes:
- `WARMUP`: statistics start after it;
- `INJECTION`: the traffic window;
- `DRAIN`.

Per-UE throughput is the ACK-confirmed bytes in [warm-up, end of traffic), divided by the window length. `summary.kpi`
gives the 5th percentile, median and geomean, overall and per flow type. Zero throughput counts as 1 bit/s in the
geomean, as in the paper.

## 2b. Traffic profiles (`TemporalProtocol.traffic`)

**`nokia_train`:** the anchor paper's training traffic in the same 6.6 MHz band.
- Half of the UEs are full buffer.
- Half are FTP model 3 with 1.5 kB packets at 500 packets/s.

**`qos_mix`:** UEs rotate over four flow types.

| Flow type | Packets | Rate | Delay budget |
|---|---|---|---|
| Delay-critical | 256 B | 1 Mbps | 5 ms |
| Interactive | 1.5 kB | 2.4 Mbps | 20 ms |
| FTP3 | 1.5 kB | 6 Mbps | best effort |
| Full buffer | – | – | best effort |

Best-effort flows have a 256 ms budget, because the packet world needs finite deadlines.

## 2c. HARQ (`TemporalProtocol.harq_processes`, `RadioFidelity.harq_chase_combining`)
- Up to 16 HARQ processes per UE, with one transport block per UE per TTI. A ready retransmission goes first;
  otherwise new data goes on the lowest free process.
- A packet has at most one transport block in flight, so its bytes are still confirmed in order.
- With Chase combining, a retransmission is decoded with the summed SINR of all its attempts.

## 2d. Mobility and handover

**Mobility (`RadioFidelity.mobility_update_m`).**
- UEs move at constant velocity.
- A UE's Sionna model is re-attached at its new position every `mobility_update_m` metres, with the same random
  seed. Shadowing and the LOS draw stay frozen and the geometry evolves (Sionna 2.0.1 has no spatial consistency).
- Wrap-around uses the nearest mirror image of each site.

**Handover (`RadioFidelity.handover`, `simulator/phase4_handover.py`).** 3GPP event A3. Defaults:
- hysteresis 3 dB;
- time to trigger 160 ms;
- layer-3 filter k = 4;
- interruption 30 ms (TS 38.133 order of magnitude).

How a handover runs:
1. **Measurement.** RSRP of every cell comes from the CSI-RS channel at each CSI occasion, smoothed by the layer-3
   filter.
2. **Leaving the source.**
   - The source cell forwards the UE's unfinished packets with their original size, delivered offset, arrival time
     and deadline.
   - HARQ processes in flight are abandoned; their bytes are sent again by the target.
   - Packets that arrive during the interruption are forwarded too.
3. **Joining the target.**
   - The target admits the UE into a free slot of the same traffic kind (40 slots per cell).
   - The UE has no CSI until its first report to the new cell.
   - Its OLLA offset starts from the cell's prior, and its PF average restarts.
4. **Accounting.** Per cell: offered = timely + failed + handed out. Every packet is resolved exactly once in the
   network.

## First results (PF baseline, 4 drops, 1,000 measured TTIs, stop-and-wait HARQ)

| Traffic | First-transmission BLER | Cell throughput | UE 5th pct | UE median | UE geomean | On time (deadline flows) |
|---|---|---|---|---|---|---|
| nokia_train | 0.092 | 43.2 Mbps | 1.04 Mbps | 2.09 Mbps | 2.02 Mbps | – |
| nokia_train, rank forced to 1 | 0.059 | 30.1 Mbps | 0.91 Mbps | 1.60 Mbps | 1.46 Mbps | – |
| qos_mix | 0.091 | 39.4 Mbps | 0.92 Mbps | 1.98 Mbps | 1.78 Mbps | 78% (5 ms: 96%, 20 ms: 71%) |

What this shows:
- **Link adaptation holds.** OLLA keeps the BLER at its 10% target in steady state.
- **The second layer matters.** It is worth 30% of cell throughput even though rank-2 CSI is less accurate, so the
  CQI-based rank rule with OLLA stays.
- **PF is QoS-blind.** It shares the band equally between full-buffer and latency-sensitive UEs, so only 71% of the
  20 ms traffic arrives on time. This is the gap a QoS-aware scheduler should close.
- **Missing comparators.** The PF baseline here is single-user per RBG. The anchor paper's comparators are MU-MIMO
  (Baseline SDS, PF Greedy) and come next.

## HARQ validation (same settings, 8 HARQ processes + Chase combining, 4 drops)

| Traffic | HARQ | BLER, all transmissions | Cell throughput | UE 5th pct | UE median | UE geomean | On time (deadline flows) |
|---|---|---|---|---|---|---|---|
| nokia_train | stop and wait | 0.13 | 43.2 Mbps | 1.04 Mbps | 2.09 Mbps | 2.02 Mbps | – |
| nokia_train | 8 processes + Chase | 0.095 | 44.3 Mbps | 0.99 Mbps | 2.13 Mbps | 2.06 Mbps | – |
| qos_mix | stop and wait | 0.13 | 39.4 Mbps | 0.92 Mbps | 1.98 Mbps | 1.78 Mbps | 78% (5 ms: 96%, 20 ms: 71%) |
| qos_mix | 8 processes + Chase | 0.095 | 40.8 Mbps | 0.90 Mbps | 2.04 Mbps | 1.83 Mbps | 75% (5 ms: 94%, 20 ms: 67%) |
| qos_mix (1 drop) | 8 processes, no combining | 0.129 | 38.8 Mbps | 0.82 Mbps | 1.91 Mbps | 1.74 Mbps | 71% |

What this shows:
- **Chase combining works.** Retransmissions decode far more often, so the BLER over all transmissions falls from
  0.13 to 0.095. Without combining, extra processes alone do not help.
- **More processes, more throughput.** UEs no longer sit idle while a transport block waits for its ACK.
- **Stop-and-wait flattered PF.** A UE with a block in flight could not be scheduled, which throttled full-buffer
  UEs and left room for deadline traffic. With realistic HARQ the full-buffer UEs compete every TTI, and on-time
  delivery of deadline flows drops from 78% to 75%. The QoS gap a smarter scheduler must close is larger than it
  looked.

From here on, step-2 runs use 8 HARQ processes with Chase combining.
