# Phase V, Round 1: causal packet/HARQ core (opt-in)

Source basis: CHPC `oran-deep-scheduler-unified`, commit
`ad2dbe09fee2921a1f036518c60f5d340e9cee1c`.

## Implemented and locally verified

- Original offered-packet identity for each local cell, UE and flow, including overflow.
- Explicit immutable byte-offset manifests for one complete grant / UE / TTI.
- At most one outstanding stop-and-wait TB per UE. Failed retry reuses the exact
  same immutable payload ranges and capacity; no partial re-packing or false new data.
- A new TB reserves known original offsets at transmission; the reservation is
  publicly observable, but the private sampled decode result does NOT mutate
  public packet backlogs, service histories or masks before ACK/NACK.
- ACK publishes confirmed offset ranges and one full-original-packet timely
  completion, at ACK time, using actual decode time for deadline eligibility.
- Partial ACK before a deadline does not pay completion reward. Failure is the
  whole original packet, not just the unserved remainder. Pending feedback can
  resolve an on-time transmission after the packet's deadline.
- Overflow and expiry are accounted by original packet size exactly once.
- A `Phase4PacketCellRunner` reuses the existing `NRGrantAssembler`, without
  changing Nokia PPO or the original diagnostic downlink/HARQ path.
- An output object from the public execute operation intentionally does not
  reveal private decoding outcomes. The actor callback receives only an
  immutable public observation.

## Verified in the packaging environment

- 14 new `test_phase4_packet_world.py` tests passed.
- 107 tests passed when combined with existing queue, transmission, HARQ and
  observer tests (CPython, Torch CPU). No Sionna/GPU/CHPC test was run.
- Smoke demonstrates indistinguishable pre-ACK state under forced success and
  failure, followed by correct ACK-time original packet outcomes.

## Deliberately NOT changed by Round 1

- The *legacy* `ServiceAwareHARQEngine` retains its old immediate-decode queue
  mutation and is **not Phase IV safe**. Do not use that engine for new RL.
- Existing Nokia PPO rate-based training and original service-aware diagnostic
  runner are preserved byte-for-byte. Phase IV trainer integration is Round 3.
- Report-based beam/RZF and MCS selection, channel/traffic clock alignment
  are Round 2; there is no radio correctness claim here.
- Global RBG-specific HARQ reservation, full NR HARQ, soft combining,
  multiple parallel HARQ processes, and multi-cell coupling are not implemented.
- The 43 Phase IV service cost components, cohort drain and physical-time GAE
  belong to Round 3. This module exposes raw original-demand events for them.
- Full-pool observation tensor formatting, policy integration, true 21-cell
  physical coupling, 273-PRB full-band simulation and deployment are later work.
- Current simple packet lists are correctness-first; workload-scale event-memory
  and latency profiling is necessary before sustained long campaigns.
- Only externally supplied packet arrival traces are supported in this path.
  Sampled arrivals will be integrated under the shared world clock in Round 3.

## New files

- `src/oran_scheduler/simulator/phase4_packet_world.py`
- `tests/simulator/test_phase4_packet_world.py`
- `scripts/run_phase4_packet_round1_smoke.py`

This ZIP installs only these new files. Review the exact base-commit check
before unpacking. Keep changes on an isolated Git branch, and do not commit
until the CHPC test output has been reviewed.
