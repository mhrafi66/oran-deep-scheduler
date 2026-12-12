# Configuration

Every run of `scripts/run_sim.py` reads its settings from a TOML file:

```toml
[run]
cells = 3
traffic_slots = 400

[scheduler]
name = "MU_MLWDF"
```

Settings you leave out take the defaults below. `configs/default.toml` is a copy of this table in TOML
form that you can start from.

## Where a value comes from

Later sources win:

1. the default in this table;
2. the config file: `python scripts/run_sim.py my.toml`;
3. an environment variable named in the last column: `XR_UES=6 python scripts/run_sim.py my.toml`.
   `scripts/run_batch.py` passes per-run changes this way;
4. `--set section.key=value` on the command line: `--set traffic.xr_ues=6`.

Unknown settings in a config file are an error, so a typo does not silently fall back to a default.
True/false settings accept `true`/`false` in TOML and `1`/`0`, `true`/`false`, `on`/`off` elsewhere.
Every output file stores the settings it was run with under `summary.settings`.

This page is generated from `src/oran_scheduler/config.py` (`python -m oran_scheduler.config`);
change the help text there, not here.

## Settings

### [run]

| Setting | Default | Meaning | Variable |
|---|---|---|---|
| `cells` | `21` | Cells that schedule traffic (1-21). With the system_level preset the other sectors of the 21-cell layout still transmit at full load and interfere. | `CELLS` |
| `drop` | `0` | Random drop: picks the UE positions, shadowing and traffic. For independent repetitions, run several drops (scripts/run_batch.py runs them in parallel). | `DROP` |
| `warmup_slots` | `100` | Slots simulated before statistics start (lets link adaptation and queues settle). One slot is 0.5 ms. | `WARMUP` |
| `traffic_slots` | `1100` | Slots with packet arrivals. Throughput is measured over [warmup_slots, traffic_slots). | `INJECTION` |
| `drain_slots` | `0` | Extra slots after the last arrival, to let queued packets finish. -1 = until every deadline has passed (slow with 512-slot budgets). | `DRAIN` |
| `grant_records` | `false` | Store one record per scheduled UE and RBG in the output (SINR predicted and seen, MCS, BLER). Large: hundreds of MB on long runs. | `GRANT_RECORDS` |

### [traffic]

| Setting | Default | Meaning | Variable |
|---|---|---|---|
| `users_per_cell` | `20` | UEs per cell (at most 40). | `USERS` |
| `profile` | `"deadline_v1"` | Traffic mix: deadline_v1 (XR video, 5QI 82, voice, FTP3, full buffer), qos_mix, nokia_train (full buffer + FTP3) or legacy. See docs/traffic.md. | `TRAFFIC` |
| `xr_ues` | `4` | deadline_v1 only: XR cloud-gaming UEs per cell (the load knob). | `XR_UES` |
| `max_budget_slots` | `0` | Longest packet budget in the run, in slots; best-effort packets get this budget. 0 = automatic (512, or 8 for the legacy profile). | `DEADLINE` |

### [radio]

| Setting | Default | Meaning | Variable |
|---|---|---|---|
| `fidelity` | `"system_level"` | Radio model preset: system_level (recommended), realistic or legacy, or a comma list of RadioFidelity fields. See docs/simulator.md. | `FIDELITY` |
| `speed_kmh` | `30.0` | Speed of outdoor UEs. Indoor UEs move at 3 km/h when the fidelity preset says so (realistic and system_level do). | `SPEED_KMH` |
| `csi_period_slots` | `10` | Slots between CSI reports (10 = 5 ms). | `REPORT_PERIOD` |
| `csi_delay_slots` | `4` | Age of a CSI report when the scheduler first uses it. | `REPORT_AGE` |
| `csi_loss` | `0.05` | Probability that a CSI report is lost. | `MISSING` |
| `csi_error_db` | `-20.0` | Channel-estimation error of a report (NMSE, dB). | `NMSE_DB` |
| `channel_batching` | `"ue"` | How Sionna channels are drawn: ue (default, reproducible per UE) or cell (batched, more GPU memory). | `CHANNEL_BATCHING` |
| `channel_cache_slots` | `"auto"` | Slots of channels kept on the GPU; auto sizes it from free memory. | `CACHE_TTIS` |

### [mac]

| Setting | Default | Meaning | Variable |
|---|---|---|---|
| `harq_processes` | `8` | HARQ processes per UE (1 = stop and wait). | `HARQ_PROCESSES` |
| `harq_feedback_slots` | `4` | Slots from a transmission until its ACK/NACK can be used (4 = 2 ms, the HARQ round trip of slot-based scheduling at 30 kHz). | `ACK_DELAY` |
| `rlc_segmentation` | `true` | Several segments of one packet may be in flight on different HARQ processes, as with real RLC. Off = one transport block per packet at a time. | `RLC_SEGMENTATION` |
| `mu_max_ues` | `4` | Most UEs that may share one RBG (MU-MIMO). | `MU_MAX_UES` |
| `pf_buffer_aware` | `true` | The built-in schedulers give a UE only the RBGs its queue needs. | `PF_BUFFER_AWARE` |

### [scheduler]

| Setting | Default | Meaning | Variable |
|---|---|---|---|
| `name` | `"MU_BASELINE"` | PF, MU_BASELINE, MU_PF_GREEDY, MU_MLWDF, LDS1, LDS2 or CUSTOM. See docs/schedulers.md. | `SCHEDULER` |
| `checkpoint` | `""` | LDS1/LDS2: the trained checkpoint (.pt) to run. | `LDS_CHECKPOINT` |
| `plugin` | `""` | CUSTOM: "path/to/file.py:ClassName" of your scheduler. See docs/writing-a-scheduler.md. | `PLUGIN` |

### [debug]

| Setting | Default | Meaning | Variable |
|---|---|---|---|
| `oracle_link_adaptation` | `false` | Pick the MCS from the true SINR at decode (an upper bound, not causal). | `ORACLE_LA` |
| `reference_decoder` | `false` | Sum interference with the slow per-neighbour loop (to cross-check the vectorized decoder). | `DECODER_LOOP` |
| `lds_expert` | `false` | LDS1: run the PF expert the 1LDS actor imitates instead of the actor. | `LDS_EXPERT` |


## The radio fidelity string

`radio.fidelity` picks a preset and can switch single features on or off after it, separated by commas:

    "system_level"                          # the default: everything in docs/simulator.md
    "system_level,handover=false"           # same, without handover
    "system_level,harq_chase_combining=false,noise_figure_db=7"
    "legacy"                                # idealised: no OLLA, no CQI table, no interference-aware CSI

The field names are those of `RadioFidelity` in `src/oran_scheduler/simulator/fidelity.py`, where each
one is documented. The presets are cumulative: `realistic` adds CSI and link-adaptation realism to
`legacy`, and `system_level` adds HARQ soft combining, mobility and handover to `realistic`.
