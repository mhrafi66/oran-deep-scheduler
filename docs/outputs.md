# Output files

`scripts/run_sim.py` writes `<out>.json` (default `results/<config name>.json`) with one key,
`summary`, and with `run.grant_records = true` a second one, `grants`. While it runs it also keeps
`<out>.core.json`, rewritten every 10 slots, with the counters needed to rebuild the throughput
results if the run dies; you can delete it afterwards.

"Measured window" below means slots `run.warmup_slots` to `run.traffic_slots`.


## Throughput: `summary.kpi`

For `all` UEs and for each traffic type (`dc_5qi82`, `voip`, `xr_cg`, `ftp3`, `full_buffer`, and
`best_effort` = FTP3 and full buffer together):

| Field | Meaning |
|---|---|
| `ues` | number of UEs |
| `q05`, `median` | 5th percentile and median of per-UE throughput, Mbit/s |
| `geomean` | geometric mean, with zero throughput counted as 1 bit/s; it rewards fairness |
| `mean` | arithmetic mean |

Per-UE throughput is the bytes the UE had ACKed in the measured window, divided by its length. A UE
keeps its identity across handovers, so its bytes in all cells count. Also:

* `kpi.cell_throughput_mbps_mean`: total throughput divided by the number of active cells;
* `ue_throughput_mbps`: every UE's throughput, keyed `"cell:ue"` by the cell it started in.


## Deadlines: `summary.deadline`

For each traffic type with a deadline (not best effort). A packet counts if it arrived in the
measured window and its deadline, plus 10 slots for the last HARQ feedback, falls before the end of
the run; so whether a packet counts depends only on when it arrived.

| Field | Meaning |
|---|---|
| `packets`, `on_time`, `late`, `unresolved` | packet counts; `late` includes discarded packets |
| `on_time_fraction`, `on_time_ci95` | share on time, with a 95% Wilson interval (packets pooled) |
| `ues`, `satisfied_threshold`, `satisfied_fraction` | share of UEs with at least 99% of packets on time (98% for voice) |
| `per_ue_on_time_q05_50` | 5th percentile and median over UEs of each UE's on-time share |

`deadline_per_ue` holds the raw counts `[on time, late, unresolved]` per UE.

Short runs have few packets of some types (voice sends a frame every 20 ms), so look at `packets`
and the confidence interval before reading much into a percentage.

`timely_bytes`, `failed_bytes` and the `timely_fraction_*` fields count bytes rather than packets, by
traffic class; they are kept for comparison with older runs.


## Link quality

| Field | Meaning |
|---|---|
| `ue_rbg_grants` | scheduled (UE, RBG) pairs in the measured window |
| `predicted_sinr_db_q05_25_50_75_95` | SINR the MCS was chosen from (before the OLLA offset), quantiles |
| `actual_sinr_db_q05_25_50_75_95` | SINR at decode |
| `overestimate_db_q05_25_50_75_95` | predicted minus actual |
| `mcs_q05_25_50_75_95`, `mcs_hist` | MCS index distribution |
| `tbler_mean`, `tbler_q05_25_50_75_95`, `frac_grants_tbler_gt_0p5` | transport block error probability of each grant |
| `ues_per_rbg_hist` | how many UEs shared an RBG (1 = single user) |
| `cqi_proxy_bits_per_re_q05_25_50_75_95`, `cqi_frac_at_or_above_8` | reported rates seen by the scheduler |
| `measured_interference_over_noise_db_q05_25_50_75_95` | interference the UEs measured, relative to noise |
| `by_10tti` | per 5 ms window: grants, BLER of first transmissions, median MCS, median SINR error after OLLA |
| `olla` | ACK and NACK counts and the distribution of OLLA offsets at the end |
| `handover` | completed handovers, per UE per second, ping-pongs within 1 s, forwarded packets, and the full log |
| `power_per_subcarrier_w`, `noise_per_subcarrier_w` | the link budget used |

`by_10tti` is the place to see whether link adaptation has settled: its BLER should be near 0.10
after the warm-up.


## Settings

`summary.settings` holds every setting of the run under its upper-case name (as in
docs/configuration.md), and `summary.fidelity` the full radio model.


## Grant records: `grants`

With `run.grant_records = true`, one record per scheduled UE and RBG from the warm-up on:

| Field | Meaning |
|---|---|
| `tti`, `cell`, `rbg` | when and where |
| `retx` | a HARQ retransmission |
| `group`, `layers` | UEs on the RBG, and this UE's layers |
| `csi_age` | age in slots of the report used (-1 = no report yet) |
| `pred_db`, `act_db`, `olla_db` | predicted SINR, SINR at decode, OLLA offset |
| `mcs`, `tbler` | MCS index and the block error probability of the transport block |

These files get large (hundreds of MB for a full run).
