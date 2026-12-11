# Simulator fix, step 6: RLC segmentation and the HARQ feedback delay

Status: code done and tested on 2026-12-11 (commit d822356). This note records what was wrong, what changed and
what it does to the deadline results.

## How it was found

A review of the simulator against the O-RAN downlink workflow followed one packet from the core network, through
the CU (SDAP, PDCP) and the DU (RLC, MAC scheduler, HARQ), to the UE. Every stage matched a real network except
one: RLC segmentation.

## The problem

With several HARQ processes, the packet world allowed a packet only **one transport block in flight at a time**
(`Phase4PacketWorld._sendable`). A UE could still use its other processes, but only for *other* packets.

That is harmless for small packets and for full-buffer UEs, which always have many packets queued. It is not
harmless for one large packet:

- An XR frame is 16.7 kB on average (TR 38.838 cloud gaming, 8 Mbps at 60 fps). It must arrive within 15 ms.
- An XR UE usually has one frame queued. After one segment of it is sent, the frame offers no more bytes until
  that segment's ACK arrives, 2 TTIs later.
- So an XR UE could be served **at most every other slot**, whatever the scheduler wanted.

A real gNB does not work like this. The RLC entity cuts one SDU into segments and sends them in consecutive slots
on different HARQ processes; the UE's RLC reassembles them, whatever order they arrive in (TS 38.322).

This artificial limit held back every scheduler on exactly the traffic the deadline evaluation is about. It is a
likely part of the deadline_v1 result that no scheduler, deadline-aware or not, could satisfy XR even at 2 XR UEs
per cell.

## What changed

A new switch, `rlc_segmentation` (`TemporalProtocol(rlc_segmentation=True)`, or `RLC_SEGMENTATION=1` for
`scripts/diagnostics/link_fidelity_diag.py` and the training scripts). It is off by default, so every earlier run
replays exactly. With it on:

| Behaviour | Real RLC / PDCP | Packet world |
|---|---|---|
| Segments of one packet in flight | as many as there are HARQ processes | same |
| ACK order | segments may be confirmed out of order; the UE reassembles | same: a packet completes when every byte is ACKed |
| A segment whose HARQ process gives up | RLC ARQ resends it, before new data | it becomes a gap that the next transport block resends first |
| Deadline passed | the PDCP discard timer drops the SDU; no new segments | no new segment goes out; segments already in flight still resolve (one decoded by the deadline can complete the packet on time), then the packet fails |
| Handover | lossless forwarding of what is not confirmed | the in-order confirmed prefix is forwarded as delivered; the target resends the rest |

The HARQ feedback delay (TTIs from a transmission until its ACK/NACK can be used) is now a setting too:
`ACK_DELAY=N` (default 2, the old value).

Tests: `tests/simulator/test_rlc_segmentation.py` (19 tests: one large packet sent every TTI, out-of-order ACKs,
resend of given-up segments, no new segment after the deadline, handover, and a randomized byte-accounting check
over 12 seeds). All 550 simulator and scheduler tests pass.

## Smoke test (2026-12-11)

**Setting:** the deadline_v1 world (21 cells, 20 UEs per cell, `system_level()`, 8 HARQ processes), N_XR = 4,
evaluation drop 0, 100 TTIs of warm-up, then 300 measured TTIs. One drop and about 9 XR frames per UE, so the
numbers are indicative only.

| Scheduler | World | XR UEs satisfied | XR frames on time | 5QI 82 on time | BE geomean (Mbps) | Cell (Mbps) | BLER |
|---|---|---|---|---|---|---|---|
| MU Baseline | old (1 TB per packet, HARQ 1 ms) | 8.3% | 23.0% | 100% | 6.12 | 78.8 | 0.063 |
| MU Baseline | RLC segmentation, HARQ 1 ms | 20.2% | 37.7% | 100% | 5.85 | 78.6 | 0.061 |
| MU Baseline | RLC segmentation, HARQ 2 ms | 10.7% | 35.0% | 100% | 5.56 | 75.8 | 0.056 |
| MU M-LWDF | old (1 TB per packet, HARQ 1 ms) | 34.5% | 58.0% | 100% | 5.51 | 78.9 | 0.066 |
| MU M-LWDF | RLC segmentation, HARQ 1 ms | 58.3% | 79.7% | 100% | 4.99 | 77.9 | 0.063 |
| MU M-LWDF | RLC segmentation, HARQ 2 ms | 47.6% | 72.1% | 100% | 4.79 | 76.1 | 0.057 |

What this shows:

- **The artifact was large.** With RLC segmentation, XR frames on time rise by 15-22 points for both schedulers.
- **The realistic HARQ delay gives part of it back** (2-8 points of XR frames on time), as expected: a
  retransmission now comes 2 ms after the failed attempt instead of 1 ms.
- **Best-effort geomean falls 5-13%**: XR frames now get the capacity they ask for, and that capacity comes from
  best-effort UEs. 5QI 82 and voice are unaffected.
- **M-LWDF benefits most** (XR satisfied 34.5% -> 47.6%), because it is the scheduler that tries to serve XR
  frames before their deadline. Under the old rule it could not.

**Every scheduler and script runs in the corrected world** (second smoke, 21 cells, 20 + 100 TTIs): PF, MU PF
Greedy, 1LDS-DSACD and 2LDS-SACD (the existing deadline_v1 checkpoints) evaluate with no unresolved packets, and
the training script (`train_lds_sac.py`, both designs) runs 40 TTIs and writes a checkpoint.

The comparators have **not** been re-run or retrained under the corrected world yet.
