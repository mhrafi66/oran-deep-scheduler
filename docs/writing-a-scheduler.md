# Writing a scheduler

This page explains the plug-in interface in more detail than the README. The code is in
`src/oran_scheduler/schedulers/plugin.py`, and `examples/` holds two working schedulers.


## The contract

Your scheduler is an object with one method:

```python
def schedule(self, view: CellView) -> tuple[tuple[int, ...], torch.Tensor]
```

`run_sim.py` creates one instance (it calls the class with no arguments) and uses it for every cell
and every slot. Within a slot the cells are called in order 0, 1, ..., so `view.cell` and `view.tti`
tell you where you are. If your scheduler keeps state per cell, key it by `view.cell`.

All UE indices in the view and in your answer are *local*: 0 to `view.num_ues - 1` within the cell.
When a UE is handed over it leaves one cell's index space and appears in another's; the per-UE
history of a cell (`view.pf_history`) is kept by the simulator.


## What the view contains

Radio information, all from CSI reports (never the true channel):

* `rates[u, b]`: expected bits per resource element for UE `u` on RBG `b`, from the CQI of its
  latest report, after the OLLA correction, at the reported rank. This is what the built-in PF uses.
* `csi_valid[u, b]`: whether a report covers that entry. Without one, `rates` is a placeholder.
* `rank[u]`: 1 or 2 layers.

The precoding vectors themselves are not in the view. If you co-schedule UEs on an RBG (MU-MIMO),
the simulator computes regularised zero-forcing precoders from the reports of the UEs you put
together, and the MCS of each from the predicted post-precoding SINR. A bad grouping is therefore
punished the way it would be in a real system: lower MCS, or decoding errors.

HARQ:

* `retransmitting`: UEs with a retransmission due this slot. It goes out on the RBGs and layers of the
  first transmission; `retry_matrix` shows where.
* `can_take_new_data[u]`: the UE is connected, has a free HARQ process and has no retransmission due.
  Only these UEs may get new data.

Queues (`observation`, a `PublicCellObservation`):

* `observation.flows`: one entry per flow, with `ue_index`, `eligible_unsent_bytes` and `packets`;
  each packet has `arrival_tti`, `deadline_tti` (last slot in which it counts as on time) and the
  bytes not yet delivered.
* Shortcuts: `queued_bytes(u)`, `head_of_line_delay(u)`, `earliest_deadline(u)`.

Fairness:

* `pf_history.averages[u]`: the UE's average delivered throughput (bytes per slot, from ACKs);
* `pf_ranking`: eligible UEs in proportional-fair order.

Other: `data_re_per_rbg` (data resource elements per RBG and slot, to turn bits per RE into bytes)
and `max_layers` (the `mac.mu_max_ues` setting).


## What to return

`(shortlist, matrix)`.

The shortlist is the set of UEs the cell considers this slot (at most 10, as a real DU's time-domain
scheduler would pass to the frequency-domain one). Retransmitting UEs must be on it.

`matrix` is an `[8, 18]` integer tensor. Each column is an RBG; the rows of a column list the UEs
sent on it, padded with -1. One UE in a column is single-user transmission on that RBG; two or more
is MU-MIMO. A UE's layers are counted by the simulator from its rank, so a rank-2 UE takes one row.

`check_allocation` enforces these rules before anything is transmitted:

* shortlist: at most 10 distinct, valid UEs, including every retransmitting UE;
* matrix: shape [8, 18]; every non-negative entry of `view.retry_matrix` unchanged; no UE twice in a
  column; at most `max_layers` UEs per column; only shortlisted UEs; new data only for UEs with
  `can_take_new_data`.

A broken rule raises `ValueError` with a message, and the run stops. That is on purpose: a scheduler
that breaks the rules has a bug, and silently fixing its answer would hide it.

The amount of data sent is decided by the simulator: each UE's transport block is sized from its
MCS and the RBGs you gave it, and filled from its queue (most urgent packet first, with RLC
segmentation). Giving a UE more RBGs than its queue needs wastes them.


## Two ways to build the matrix

**Rank, then let `su_allocation` place.** `su_allocation(view, ranking)` makes the shortlist from the
retransmitting UEs and then your ranking, and assigns each free RBG to the shortlisted UE with the
best rate relative to its PF average, stopping a UE once its queue fits (`buffer_aware=True`). The
result is always valid. `examples/edf_scheduler.py` is the whole of an earliest-deadline-first
scheduler in this style.

**Fill it yourself.** Start from `view.retry_matrix.clone()` and write UE indices into the free
places. `examples/max_rate_scheduler.py` does this for a single-user max-rate rule. For MU-MIMO, put
more than one UE in a column. The view does not give you the reported channel vectors, so a
grouping rule has to work from rates, ranks and its own memory of which groups decoded well. The
built-in MU schedulers do estimate a group's sum rate from the full reports; see `schedulers/mu_sds.py`
if you need that level of detail.


## Learned schedulers

`run_sim.py` runs a trained policy like any other scheduler: load the weights in your class's
`__init__` and run the network in `schedule`. Keep it on the GPU, and switch off gradient tracking
(`torch.inference_mode()`), because `schedule` is called 21 times per slot.

To train, drive the network yourself:

```python
import torch
from oran_scheduler.simulator.scenario import TemporalProtocol
from oran_scheduler.simulator.temporal_world import TemporalWorld
from oran_scheduler.simulator.fidelity import RadioFidelity

protocol = TemporalProtocol(active_cells=21, users=20, prbs=18, injection=1100, deadline=512,
                            ack_delay=4, report_age=4, report_period=10, missing=.05, nmse_db=-20.,
                            speed_kmh=30., packet_bytes=128, arrival_probability=.35,
                            traffic='deadline_v1', xr_ues=4, harq_processes=8, rlc_segmentation=True)
world = TemporalWorld(protocol, layout_seed=27111901, cohort_seed=91000, prices=torch.zeros(21, 43, dtype=torch.float64),
                      version=0, device='cuda:0', fidelity=RadioFidelity.system_level(),
                      pf_buffer_aware=True, mu_max_ues=4)
for t in range(protocol.injection):
    world.radio.publish(t)                        # CSI reports for this slot
    transition, decisions, _ = world.policy_step('CUSTOM', my_scheduler)
    # transition.cells[c] holds what happened in cell c: delivered and failed bytes per UE, ...
```

This is what `run_sim.py` does inside (with the settings of the config), so reading it alongside is
the quickest way to see how the reward signals you might want (on-time bytes, throughput, packet
drops) are read out. The training scripts `scripts/train_nokia_ppo.py` and
`scripts/train_nokia_sac.py` are complete examples of training a policy against this world.


## Speed

The simulator spends most of a slot on the radio side, so a scheduler that takes a few milliseconds
per call does not slow it down much. Avoid Python loops over all UEs and RBGs with tensor indexing in
the inner loop; collect what you need with `.tolist()` once, or work on whole tensors.
