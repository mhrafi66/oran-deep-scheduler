# oran-deep-scheduler

A multi-cell 5G NR downlink simulator for testing radio schedulers, learned or hand-written.
It is built on [Sionna](https://nvlabs.github.io/sionna/) and PyTorch and runs on one GPU.

The simulator plays the part of the gNB's distributed unit (DU) around the scheduler: CSI reports,
link adaptation, HARQ, RLC segmentation, packet queues with deadlines, mobility and handover. Your
scheduler is called once per cell and slot. It sees only what a real DU would see at that moment
(aged and possibly lost CSI reports, its queues, its HARQ state, never the true channel) and returns
an allocation of UEs to resource block groups. The simulator then precodes, picks the MCS, transmits
over a Sionna channel with interference from all 21 cells, and decodes.

We wrote it because learned schedulers are often evaluated in simulators that give the scheduler
perfect, instantaneous channel knowledge and one transmission per packet. Under those conditions a
learned policy can look much better than it will in a real network. Here all schedulers, the
classical ones included, see the same delayed and imperfect information and go through the same
transmit path, so a comparison between them means something.

You can use it to:

* compare your scheduler against the built-in ones on throughput, fairness and packet deadlines;
* train a learned scheduler (the network is a PyTorch object you can step slot by slot);
* study one effect at a time: every realism feature can be switched off on its own.

It is research code. It has about 380 unit tests and its results are reproducible bit for bit for a
given seed, but it is not a product. See [Limitations](#limitations).


## Contents

1. [Install](#install)
2. [Quick start](#quick-start)
3. [What is where](#what-is-where)
4. [Configuration](#configuration)
5. [Writing your own scheduler](#writing-your-own-scheduler)
6. [Included schedulers](#included-schedulers)
7. [What the simulator models](#what-the-simulator-models)
8. [Output](#output)
9. [Running many experiments](#running-many-experiments)
10. [Limitations](#limitations)
11. [Citing](#citing) and [License](#license)


## Install

You need Linux, Python 3.11 or newer and an NVIDIA GPU with CUDA. A 3-cell run needs about 1 GB of GPU
memory; a full 21-cell run with 20 UEs per cell needs about 7 GB.

    git clone https://github.com/mhrafi66/oran-deep-scheduler.git
    cd oran-deep-scheduler
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .

`requirements.txt` pins Sionna 2.0.1, the version we test with. Sionna's API changes between
releases, so other versions may not work.

To check the install, run the tests (under a minute):

    pytest


## Quick start

    python scripts/run_sim.py configs/quickstart.toml

This simulates 3 cells with 20 UEs each for 250 slots (125 ms) with the built-in MU-MIMO baseline
scheduler. It takes about three minutes and prints

    MU_BASELINE on 3 cells x 20 UEs, traffic deadline_v1, slots 50-250 (186 s wall clock)
      UE throughput Mbit/s: 5th pct 0.0152  median 5.7266  geomean 0.8706  | cell mean 93.394
      dc_5qi82     packets on time 100.0%   UEs satisfied 100.0%   (522 packets)
      voip         packets on time 100.0%   UEs satisfied 100.0%   (8 packets)
      xr_cg        packets on time 75.9%   UEs satisfied 66.7%   (58 packets)
      mean transport-block error rate 0.038, median MCS 11.0

The full results go to `results/quickstart.json`. To try another scheduler, change one setting:

    python scripts/run_sim.py configs/quickstart.toml --set scheduler.name=MU_MLWDF

To run your own scheduler (here the earliest-deadline-first example in `examples/`):

    python scripts/run_sim.py configs/my_scheduler.toml

A short run like this only checks that things work. Numbers worth reporting need the full 21-cell
layout (`configs/default.toml`), longer runs and several drops; see
[Running many experiments](#running-many-experiments).


## What is where

    configs/                 run settings (TOML); default.toml lists every setting with its default
    examples/                two custom schedulers to copy from, and an example batch file
    scripts/
      run_sim.py             run one simulation and write a JSON summary
      run_batch.py           run many simulations in parallel on one GPU node
      train_nokia_ppo.py     train the 1LDS baseline with PPO
      train_nokia_sac.py     train the 1LDS and 2LDS baselines with discrete SAC
      summarize.py           a table of the results in a folder of runs
      calibrate_geometry.py  check the layout's coupling-loss and SINR distributions
    docs/                    longer explanations (start with docs/configuration.md)
    src/oran_scheduler/
      config.py              every setting: name, default, help text
      simulator/             the network
        temporal_world.py      the top level: one call = one slot for all 21 cells
        network.py             transmit, interfere and decode for all cells together
        radio.py               Sionna channels, CSI reports, interference measurement
        channel.py, topology.py    UMa channel and the 7-site hexagonal layout
        packets.py             queues, packet deadlines, RLC segmentation, HARQ bookkeeping
        scenario.py            traffic profiles and timing (CSI period, HARQ feedback delay)
        fidelity.py            the realism switches and their presets
        handover.py, mobility.py   A3 handover and UE movement
        transport_block.py, nr_grants.py   transport block sizes and decoding
      schedulers/            built-in schedulers and the plug-in interface
        plugin.py              CellView, check_allocation, su_allocation: read this first
        pf.py                  proportional fair
        mu_sds.py              MU-MIMO user grouping (baseline, PF greedy, M-LWDF)
        nokia_1lds.py, nokia_2lds.py   the learned baselines of Kela et al.
      phy/                   CSI, link adaptation (MCS, OLLA), MU-MIMO precoding and rates
      rl/                    PPO and SAC parts used by the training scripts
    tests/                   unit tests, laid out like src/

To plug in a scheduler you need to read `schedulers/plugin.py` and one example, nothing else. To
change the radio model, start at `simulator/temporal_world.py` and follow the calls.


## Configuration

A run is described by a small TOML file. Settings you leave out take their defaults, so a config only
needs what differs. `configs/default.toml` lists every setting with a comment, and
[docs/configuration.md](docs/configuration.md) is the full reference. The ones you will change most:

| Setting | Default | What it does |
|---|---|---|
| `run.cells` | 21 | Cells that schedule traffic. The rest of the 21-cell layout still interferes. |
| `run.drop` | 0 | Random drop: UE positions, shadowing, traffic. Repeat runs with other drops. |
| `run.warmup_slots` | 100 | Slots before statistics start. One slot is 0.5 ms. |
| `run.traffic_slots` | 1100 | Slots with packet arrivals; statistics run from the warm-up to here. |
| `traffic.users_per_cell` | 20 | UEs per cell. |
| `traffic.profile` | `deadline_v1` | Traffic mix, see below. |
| `traffic.xr_ues` | 4 | XR video UEs per cell, the load knob of `deadline_v1`. |
| `radio.fidelity` | `system_level` | Radio model preset; `legacy` is the idealised one. |
| `radio.speed_kmh` | 30 | Outdoor UE speed (indoor UEs move at 3 km/h). |
| `radio.csi_period_slots` | 10 | Slots between CSI reports. |
| `radio.csi_delay_slots` | 4 | Age of a report when the scheduler first sees it. |
| `mac.harq_processes` | 8 | HARQ processes per UE. |
| `mac.harq_feedback_slots` | 4 | Slots until an ACK/NACK can be used (2 ms). |
| `mac.rlc_segmentation` | true | Several segments of one packet may be in flight at once. |
| `mac.mu_max_ues` | 4 | Most UEs sharing one RBG (MU-MIMO). |
| `scheduler.name` | `MU_BASELINE` | Which scheduler; `CUSTOM` for yours. |
| `scheduler.plugin` | | For `CUSTOM`: `"path/to/file.py:ClassName"`. |

A setting can be given in three places, and later ones win:

1. the config file;
2. an environment variable with the setting's upper-case name (`SCHEDULER=PF`, `XR_UES=6`; the names
   are listed in docs/configuration.md). `run_batch.py` works this way;
3. `--set section.key=value` on the command line, as often as you like.

The settings a run actually used are saved in its output under `summary.settings`, so every result
file says how it was made.

### Traffic profiles

* `deadline_v1` (default). In each cell: 4 UEs with 5QI 82 delay-critical traffic (255-byte packets,
  2 ms apart on average, 9 ms deadline), 4 voice UEs (3GPP VoIP model, 80 ms deadline), `xr_ues` UEs
  with cloud-gaming video (3GPP TR 38.838: 8 Mbit/s, 60 frames/s, 15 ms per frame), and the rest
  best effort, alternately FTP model 3 and full buffer. Raising `xr_ues` turns best-effort UEs into
  XR UEs, so the load points are nested.
* `nokia_train`: half full buffer, half FTP model 3 (1.5 kB packets, 500 per second).
* `qos_mix`: four flow types in turn: delay-critical (5 ms), interactive video (20 ms), FTP3, full
  buffer.
* `legacy`: small random packets with short deadlines; kept for old experiments.

Deadlines are those of the RAN: the 5QI packet delay budget minus the core-network share given in
TS 23.501. A packet still queued at its deadline is discarded, as the PDCP discard timer would do.


## Writing your own scheduler

A scheduler is any Python class with a `schedule(view)` method. The simulator calls it once per cell
and slot:

```python
from oran_scheduler.schedulers.plugin import CellView, su_allocation


class EDFScheduler:
    def schedule(self, view: CellView):
        waiting = [ue for ue in range(view.num_ues)
                   if view.can_take_new_data[ue] and view.queued_bytes(ue) > 0]
        waiting.sort(key=lambda ue: view.earliest_deadline(ue) or 10**9)
        return su_allocation(view, waiting)
```

and a config points at it:

```toml
[scheduler]
name = "CUSTOM"
plugin = "examples/edf_scheduler.py:EDFScheduler"
```

`view` holds what one cell's DU knows in that slot. UE indices are local to the cell (0-19).

| Field | Meaning |
|---|---|
| `rates` | [UEs, 18] expected bits per resource element on each RBG, from the latest CSI report after OLLA |
| `csi_valid` | [UEs, 18] whether a report covers that UE and RBG |
| `rank` | [UEs] layers the gNB would send each UE (1 or 2) |
| `can_take_new_data` | [UEs] connected, with a free HARQ process and no retransmission due |
| `retransmitting`, `retry_matrix` | HARQ retransmissions that must go out this slot, and on which RBGs |
| `observation` | queues and packets per flow: arrival slot, deadline, bytes left |
| `pf_ranking`, `pf_history` | the proportional-fair order and its throughput averages |
| `head_of_line_delay(ue)`, `earliest_deadline(ue)`, `queued_bytes(ue)` | shortcuts into `observation` |

It does not hold the true channel, the SINR at decode, or anything about the other cells.

The answer is a pair `(shortlist, matrix)`:

* `shortlist`: at most 10 distinct UEs that may be scheduled this slot; every UE in `retransmitting`
  must be on it.
* `matrix`: an `[8, 18]` integer tensor. Column = RBG, row = user slot, entry = local UE index or -1.
  More than one UE in a column means MU-MIMO on that RBG (at most `mac.mu_max_ues`). Leave the entries
  of `view.retry_matrix` where they are.

`check_allocation` rejects anything a real gNB could not send (a UE twice on one RBG, new data for a
UE without a free HARQ process, a moved retransmission) with an error saying what is wrong. Two
things save work: `su_allocation(view, ranking)` turns a ranking of UEs into a valid single-user
allocation, which is enough to try most ranking ideas, and `examples/max_rate_scheduler.py` shows
how to fill the matrix by hand. [docs/writing-a-scheduler.md](docs/writing-a-scheduler.md) covers
MU-MIMO, keeping state between slots and training.

For a learned scheduler you can also drive the network from your own Python loop instead of
`run_sim.py`: `TemporalWorld.policy_step('CUSTOM', scheduler)` advances all cells by one slot and
returns what happened. The training scripts of the learned baselines work this way.


## Included schedulers

| `scheduler.name` | What it is |
|---|---|
| `PF` | Single-user proportional fair: each RBG goes to the UE with the best reported rate relative to its average throughput. Buffer-aware by default. |
| `MU_BASELINE` | MU-MIMO in three steps: PF shortlists 10 UEs, single-user PF gives each RBG one UE, then more UEs are added to each RBG (up to `mu_max_ues`), taking the first in PF order that raises the RBG's estimated sum rate. Estimates use only the reports and the same regularised zero-forcing precoder that is transmitted. |
| `MU_PF_GREEDY` | As `MU_BASELINE`, but among the UEs that raise the sum rate it adds the one with the largest PF sum. |
| `MU_MLWDF` | `MU_BASELINE` ranked by the M-LWDF metric (Andrews et al. 2001): the PF ratio scaled by the head-of-line delay relative to the deadline. The strongest classical baseline on deadline traffic. |
| `LDS1`, `LDS2` | The learned schedulers of Kela, Liu and Valcarce (below). Need a trained checkpoint. |
| `CUSTOM` | Yours. |

We have also included the learned schedulers from P. Kela, B. Liu and A. Valcarce, "From Simulation
to Practice: Generalizable Deep Reinforcement Learning for Cellular Schedulers", so that there are
learned baselines to compare against: the one-layer design 1LDS (trained with PPO and PF-expert
guidance, or with distributional discrete SAC) and the two-layer design 2LDS (discrete SAC). We wrote
them from the paper's description. They are trained in this simulator with
`scripts/train_nokia_ppo.py` and `scripts/train_nokia_sac.py`, whose docstrings list the paper's
hyperparameters. No trained weights are shipped; training one takes hours on one GPU. A trained
one runs with

    python scripts/run_sim.py configs/default.toml --set scheduler.name=LDS2 --set scheduler.checkpoint=path/to/checkpoint_final.pt

[docs/schedulers.md](docs/schedulers.md) describes each scheduler in more detail. Which one does best
depends on the load and on the realism settings, so run them on your own scenario rather than
trusting a table in a README.


## What the simulator models

The default preset, `radio.fidelity = "system_level"`, is a system-level downlink model in the style
of 3GPP TR 38.901 evaluations:

* **Layout.** 7 sites with 3 sectors each (21 cells), 200 m between sites, wrap-around, and Sionna's
  3GPP urban macro (UMa) channel at 4 GHz with path loss, shadowing, indoor and outdoor UEs and
  outdoor-to-indoor loss.
* **Antennas.** A gNB panel of 12 x 8 dual-polarised elements (192 ports); UEs with 4 receive ports
  and up to 2 layers.
* **Bandwidth.** 18 PRBs at 30 kHz subcarrier spacing, 0.5 ms slots, one PRB per RBG. Transmit power
  (44 dBm) and noise (9 dB noise figure) per subcarrier are those of a full 273-PRB (100 MHz) carrier.
* **Interference.** Every cell transmits in every slot, and each UE's SINR at decode includes the
  actual precoded signals of the 20 other cells. Cells outside `run.cells` transmit at full load.
* **CSI.** A report every `csi_period_slots`, used `csi_delay_slots` after measurement, lost with
  probability `csi_loss`, with channel-estimation error. CQI is quantised to the 3GPP CQI table, the
  rank is chosen from the report, and a lost report is replaced by the last good one.
* **Link adaptation.** MCS from the reported SINR plus an outer-loop offset (OLLA) that steers the
  first-transmission block error rate to 10%. Decoding uses Sionna's PHY abstraction (BLER tables per
  MCS and code block size).
* **HARQ.** 8 processes per UE, Chase combining of retransmissions, ACK/NACK usable after 2 ms.
* **RLC and PDCP.** A large packet is split over several transport blocks, which can be in flight on
  different HARQ processes; a packet past its deadline is discarded.
* **Mobility and handover.** UEs move (30 km/h outdoors, 3 km/h indoors) and their channels evolve.
  Handover by event A3 (3 dB hysteresis, 160 ms time to trigger) with a 30 ms interruption; queued
  packets are forwarded to the new cell.

Each feature can be switched off on its own through `radio.fidelity`, e.g.
`"system_level,handover=false"`, so you can see what each one does to your scheduler.
[docs/simulator.md](docs/simulator.md) describes every model, its parameters and how we checked it.
In short: from a cold start, link adaptation brings the first-transmission BLER to 0.10-0.13 within
about 30 ms (7 drops); HARQ with Chase combining lowers the overall BLER from 0.13 to 0.095; and
handover rescues UEs that move away from their cell, without ping-pong.


## Output

`run_sim.py` writes one JSON file with a `summary`:

* `kpi`: per-UE throughput over the measured window as 5th percentile, median, geometric mean (a UE
  with zero throughput counts as 1 bit/s) and mean, for all UEs and per traffic type, and the mean
  cell throughput;
* `deadline`: for each traffic type with a deadline, the share of packets on time (with a 95%
  confidence interval) and the share of satisfied UEs (99% of packets on time; 98% for voice);
* link statistics: reported vs. actual SINR, MCS histogram, BLER, OLLA offsets, link quality per 5 ms
  (`by_10tti`) and handover counts;
* `settings`: every setting of the run.

With `run.grant_records = true` the file also holds `grants`, one record per scheduled UE and RBG.
[docs/outputs.md](docs/outputs.md) lists every field.


## Running many experiments

`scripts/run_batch.py` runs a list of simulations in parallel and sizes itself to the machine: as many
at once as the CPU cores and free GPU memory allow, with CUDA MPS so that they share the GPU well.

    python scripts/run_batch.py examples/batch_xr_load.json results/xr_load

A batch file is a JSON list of runs, each with a name, an optional config file and settings in
environment-variable form:

```json
[
  {"name": "mlwdf_xr4_drop0", "config": "configs/default.toml", "env": {"SCHEDULER": "MU_MLWDF", "XR_UES": "4", "DROP": "0"}},
  {"name": "mlwdf_xr6_drop0", "config": "configs/default.toml", "env": {"SCHEDULER": "MU_MLWDF", "XR_UES": "6", "DROP": "0"}}
]
```

Each run writes `<name>.json` and `<name>.log` into the output folder.
Then

    python scripts/summarize.py results/xr_load --by-drop

prints one table row per scheduler and load, averaged over drops: cell and UE throughput, and the share
of packets on time and of satisfied UEs for each deadline traffic type.

Be warned that full runs are slow. On an H100, a 21-cell run takes about 6-15 s per slot when 6 to 12 runs
share the GPU, so the default 1100-slot run
takes hours. Develop with 3 cells and short runs, and keep the full layout for final numbers.


## Limitations

* Downlink only: no uplink traffic, uplink scheduling or uplink control errors.
* One 18-PRB band rather than a full carrier: the scheduler decides over 18 RBGs, while power, noise
  and interference are scaled as for a full carrier.
* No control-channel (PDCCH) limits; DMRS and other overhead enter only through a fixed number of data
  resource elements per RBG.
* The channel is sampled once per slot; fading within a slot is ignored.
* All cells of a run use the same scheduler.
* It is slow, and it needs an NVIDIA GPU.


## Citing

If you use the simulator in published work, please cite it. GitHub's "Cite this repository" button
gives the entry from `CITATION.cff`:

    @software{mazumder_oran_deep_scheduler,
      author = {Mazumder, Md Mumtahin Habib Ullah},
      title  = {oran-deep-scheduler: a Sionna-based multi-cell downlink simulator for testing radio schedulers},
      year   = {2026},
      url    = {https://github.com/mhrafi66/oran-deep-scheduler}
    }

If you use the LDS baselines, please cite the paper by Kela, Liu and Valcarce as well.


## License

Apache License 2.0; see [LICENSE](LICENSE). Sionna is Apache-2.0 licensed as well.
