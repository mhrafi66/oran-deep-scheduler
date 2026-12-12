# What the simulator models

This page describes the default model, `radio.fidelity = "system_level"`, part by part: what is
modelled, the parameters, where the code is, and how we checked it. Each part has a switch in
`RadioFidelity` (`src/oran_scheduler/simulator/fidelity.py`), so it can be turned off for an
ablation (see docs/configuration.md, "The radio fidelity string").


## Time and frequency

* 30 kHz subcarrier spacing, 0.5 ms slots. Every setting in slots is in these units.
* The scheduler works on an 18-PRB band (6.48 MHz) with one PRB per RBG, so 18 RBGs per slot. This is
  a slice of a carrier, kept small so that 21 cells with 192-port arrays fit on one GPU.
* Transmit power and noise are scaled as for a full 273-PRB (100 MHz) carrier: 44 dBm per cell spread
  over all 273 PRBs, thermal noise at 294 K with a 9 dB UE noise figure. The SINR per subcarrier is
  therefore what a UE would see on a fully loaded 100 MHz carrier.
* 144 data resource elements per PRB and slot (12 subcarriers x 12 data symbols) for transport block
  sizing.


## Layout and channel

* 7 sites, 3 sectors each, 200 m inter-site distance, wrap-around (each link uses the nearest mirror
  image of a site), built with Sionna's `gen_hexgrid_topology`.
* Sionna's 3GPP TR 38.901 urban macro (UMa) model at 4 GHz: path loss, shadowing, LOS probability,
  indoor UEs with outdoor-to-indoor loss (the "low" model), and a 3D channel per antenna pair.
* gNB: one panel of 12 x 8 dual-polarised elements, 192 ports, TR 38.901 element pattern, 25 m high.
  UE: 1 x 2 dual-polarised elements, 4 ports, omnidirectional, 1.5 m high.
* UEs attach to their strongest cell (`strongest_cell_association`), like RSRP-based attachment.

`scripts/calibrate_geometry.py` prints the coupling-gain and downlink-geometry CDFs that 3GPP uses to
calibrate system simulators. Compared with the 3GPP Dense Urban configuration A curves (arXiv
2205.03278, Figures 10 and 11), the SINR at decode matches from the 25th to the 95th percentile
(median 15.6-16.7 dB against 16 dB). Two known gaps: coupling gain is about 6 dB low because all UEs
are at 1.5 m rather than on building floors, and the worst 5% of SINR samples are lower than the 3GPP
geometry because beamformed interference is bursty.


## Interference

Every cell transmits in every slot. The UE's SINR at decode is computed from the actual precoded
transmissions of all 21 cells on that RBG through the true channel, with MRC reception. Cells that are
not active (`run.cells` < 21) transmit full-load interference (`background_load`). The code is in
`simulator/network.py` and `simulator/coupled_decoder.py`.


## CSI reporting

`simulator/radio.py`, `simulator/csi_report_adapter.py`.

* A UE measures its channel every `radio.csi_period_slots` (default 10, i.e. 5 ms) and the report
  reaches the scheduler `radio.csi_delay_slots` later (default 4, 2 ms). Until the next report the
  scheduler uses the old one.
* A report is lost with probability `radio.csi_loss` (5%); the scheduler then keeps the last good
  report (`csi_reuse_last_report`).
* Channel-estimation error: Gaussian with NMSE `radio.csi_error_db` (-20 dB).
* The report includes the UE's measured interference (`interference_aware_csi`), smoothed over
  reports (`interference_filter = 0.2`).
* CQI is quantised to the TS 38.214 CQI table 2 (`cqi_3gpp_table`); the rank (1 or 2) is chosen from
  the CQI table (the rank with the larger CQI rate), and the gNB lowers rank 2 to rank 1 when the
  SINR after the UE's OLLA back-off favours it (`rank_adaptation = "cqi_olla"`).


## Link adaptation

`phy/link_adaptation.py`.

* MCS from the predicted SINR minus the UE's OLLA offset, MCS table 2 (up to 256-QAM).
* OLLA per UE: +1 dB after a NACK, -0.11 dB after an ACK, which aims at a 10% first-transmission
  BLER. Until its first ACK a UE moves in 3 dB steps, and a new UE starts from its cell's mean offset.
* The schedulers' rate estimates use the OLLA-corrected rates too (`olla_scheduler_rates`).
* Decoding: Sionna's PHY abstraction (`sionna.sys.PHYAbstraction`) gives the transport block error
  rate from the effective SINR, MCS and code block size; the outcome is drawn from it.

Check: with PF on 21 cells (7 drops, 300 slots), the first-transmission BLER over the last 50 slots was
0.110 (range 0.099-0.129). From a cold start, OLLA reaches the target within about 60 slots and then
stays at 10-13% without drift. The median SINR over-estimate left after OLLA is 2-3 dB.


## HARQ

`simulator/packets.py`, `simulator/transport_block.py`.

* `mac.harq_processes` (8) processes per UE. A UE with no free process cannot get new data.
* ACK/NACK can be used `mac.harq_feedback_slots` (4 = 2 ms) after the transmission. ECC Report 296
  (Table 3) gives 2-3 ms HARQ round trips for slot-based scheduling at 30 kHz.
* A retransmission is sent on the same RBGs and layers with the same MCS, before any new data, and is
  combined with the earlier copies (Chase combining: the SINRs of all attempts add). A transport block
  gets at most 3 transmissions; after that its bytes go back to the queue to be sent again, as RLC
  ARQ would do.

Check: with 8 processes and Chase combining the BLER over all transmissions fell from 0.13 (stop and
wait, no combining) to 0.095 and cell throughput rose 3% (PF, 4 drops).


## Queues, RLC and PDCP

`simulator/packets.py`, `simulator/edf_packer.py`.

* Each UE has one flow with its packets. A transport block is filled from the packet with the earliest
  deadline first.
* RLC segmentation (`mac.rlc_segmentation`): a packet larger than one transport block is split, and
  its segments can be in flight on several HARQ processes at once. A packet counts as delivered when
  all its bytes are ACKed; out-of-order ACKs are kept.
* PDCP discard: no new segment of a packet is sent after its deadline, and the packet counts as late.
* Best-effort traffic has a 512-slot (256 ms) budget, close to 5QI 9's 300 ms, so every packet is
  eventually resolved. Full-buffer queues are capped at 64 kB.

Without segmentation (the old rule, `rlc_segmentation = false`) a packet can only have one transport
block in flight, which throttles large XR frames to one block per HARQ round trip. Switching it on
raised the share of satisfied XR UEs a lot for every scheduler (for example from 35% to 58% for
M-LWDF in one 21-cell test), so leave it on unless you study that effect.


## Traffic

`simulator/scenario.py`, `simulator/qos_flows.py`. See the traffic profiles in the README. The
`deadline_v1` flows follow 3GPP models:

| Flow | Model | Packet | Deadline in the RAN |
|---|---|---|---|
| `dc_5qi82` | 5QI 82 delay-critical GBR (TS 23.501) | 255 B, Poisson, mean gap 2 ms | 9 ms (10 ms PDB minus 1 ms core) |
| `voip` | 3GPP VoIP on/off model, 5QI 1 | 40 B frames | 80 ms (100 ms minus 20 ms core) |
| `xr_cg` | TR 38.838 cloud gaming, 8 Mbit/s, 60 frames/s; frame size and arrival jitter are truncated Gaussians (size std 10.5%, jitter std 2 ms) | 16.7 kB frames on average | 15 ms |
| `ftp3` | FTP model 3, 1.5 kB at 500 packets/s (6 Mbit/s) | 1.5 kB | best effort |
| `full_buffer` | always backlogged | 20 kB chunks | best effort |


## Mobility and handover

`simulator/mobility.py`, `simulator/handover.py`.

* Outdoor UEs move at `radio.speed_kmh` (30 km/h), indoor UEs at 3 km/h, at constant velocity. Every
  0.5 m a UE's channel is regenerated at its new position with the same random seed, so the geometry
  changes. Fast fading follows the Doppler of the UE's speed in between.
* Handover by 3GPP event A3: a neighbour's RSRP (layer-3 filtered, k = 4) exceeds the serving cell's
  by 3 dB for 160 ms. The UE is then out of service for 30 ms. Its unfinished packets are forwarded
  with their deadlines; HARQ processes in flight are dropped and their bytes resent by the new cell.
  In the new cell it has no CSI until its first report, its OLLA offset starts from the cell's mean
  and its PF average restarts.

Check: over 6 paired drops of 1.5 s, switching handover on changed no network-level KPI beyond its
standard error, produced no ping-pong, and helped the UEs that had moved away from their cell (mean
+0.23 Mbit/s for the 42 UEs handed over). Limitation: Sionna 2.0.1 has no spatial consistency, so
shadowing is frozen while a UE moves and handovers come from geometry and fast fading only; the
handover rate is probably underestimated.


## Reproducibility

A run is fully determined by its settings: `run.drop` fixes the layout seed (`27111901 + drop`) and the
traffic seed (`91000 + drop`), and channel draws are seeded per UE. Two runs with the same settings on
the same GPU and software versions give identical output files, timings aside. We use this to check
refactors: the six built-in schedulers produce bit-identical summaries before and after a change.
