# Deadline traffic evaluation spec (`deadline_v1`), pre-registered

**Status: frozen** on 2026-12-07, approved by the project owner. The commit that adds this file is the freeze
point.

- It was made before any learned scheduler (ours included) was trained or evaluated on this traffic.
- Before it, only two 3-cell smoke runs (MU Baseline and MU M-LWDF, 200 TTIs) were made, to check that the
  code runs.
- After the freeze, any change is logged in section 9 with its reason.
- Every result is reported, including those where our model loses.

## 1. Why this spec exists

The current `qos_mix` is too easy:

- MU Baseline already gets 96.6% of deadline packets on time.
- Its deadline flows are light: 1 Mbps and 2.4 Mbps per UE.

So it cannot separate a deadline-aware scheduler from a deadline-blind one.

The fix is not to hand-pick traffic that favours our model. Instead:

1. Take every traffic parameter from 3GPP or ITU documents.
2. Sweep the load from comfortable to overloaded, rather than choosing one load point.
3. Include a classical deadline-aware heuristic, so our model must beat the best non-learned answer and not
   only deadline-blind ones.
4. Fix the metrics and the win rule (section 6) before any result exists.

## 2. Traffic: one standard source per flow

Each cell keeps **20 UEs**, as settled. UEs are assigned to flow types in a fixed rotation (by index, as
today), so every scheduler sees exactly the same UEs, positions and packet arrivals.

Delay terms:

- **PDB** (packet delay budget): the 3GPP limit on how long a packet may take.
- **RAN deadline**: the part of the PDB the radio scheduler gets.
- TS 23.501 gives the radio part as the PDB minus a static core-network share (its notes to Table 5.7.4-1).

| Flow | Standard | Packets | RAN deadline | UEs per cell |
|---|---|---|---|---|
| **XR / cloud gaming (CG)**, downlink | 3GPP TR 38.838 (CG model) | one video frame every 1/60 s; see below | **15 ms = 30 TTIs** | N_XR, swept (section 3) |
| **Delay-critical** (discrete automation) | TS 23.501, 5QI 82: delay-critical GBR, PDB 10 ms, PER 1e-4, MDBV 255 B | 255 B, Poisson, mean one packet per 2 ms (1 Mbps) | 10 ms − 1 ms core = **9 ms = 18 TTIs** | 4 |
| **Voice** (VoIP) | TS 23.501, 5QI 1: PDB 100 ms; 3GPP / IMT-Advanced VoIP model | AMR 12.2 kbps: 40 B every 20 ms while talking; 2-state Markov on/off, 50% activity | 100 ms − 20 ms core = **80 ms = 160 TTIs** | 4 |
| **Best effort: FTP3** | Nokia anchor paper / 3GPP FTP model 3; 5QI 9 | 1.5 kB at 500 packets/s (6 Mbps) | 256 ms (the simulator's longest budget; 5QI 9 allows 280 ms) | (12 − N_XR) / 2 |
| **Best effort: full buffer** | Nokia anchor paper; 5QI 9 | always backlogged | 256 ms | (12 − N_XR) / 2 |

**XR frame model** (3GPP TR 38.838 v17.0.0, clause 5.1.1 and Table 5.4.1-1, checked in the TR itself):

- Rate: **8 Mbps** at 60 fps, so the mean frame is 8e6 / (60 x 8) = 16,667 B.
  - Table 5.4.1-1 lists both 30 and 8 Mbps as baseline CG rates.
  - 8 Mbps is used because one 30 Mbps stream would take about a third of our 18-PRB cell. 8 Mbps also keeps
    the number of XR UEs per cell in the range where a capacity can be measured.
- Each UE's frames are shifted by its own random offset (TR 38.838 clause 5.1.1).
- 5QI 89 ("visual content for cloud/edge/split rendering": PDB 15 ms, 17,000 B maximum burst) is attached
  as metadata.
- Frame size: truncated Gaussian; STD 10.5% of the mean, cut to 50–150% of the mean.
- Arrival jitter: truncated Gaussian; mean 0, STD 2 ms, cut to ±4 ms.
- **Satisfied XR UE:** more than 99% of its frames are delivered within the 15 ms deadline.
- **XR capacity:** the largest N_XR at which at least 90% of the XR UEs are satisfied.

Other choices made here:

- **Delay-critical: why 5QI 82.** Its 255-byte burst, 10 ms PDB and 1 ms core share are confirmed by several
  copies of TS 23.501.
  - Its PER target of 1e-4 cannot be measured on 250 packets per UE.
  - So the spec reports the pooled miss rate with its confidence interval, and calls a UE satisfied at 99%
    on time.
- **Voice: why include it.** It adds almost no load. But it adds many tiny periodic packets, which is real
  busy-hour behaviour, and it penalizes schedulers that starve small flows.
  - **Satisfied voice UE:** 98% of packets on time. This is the IMT-Advanced / 3GPP VoIP criterion.
- **Best effort: why keep it.** Full-buffer UEs keep every cell saturated at every load point (busy hour).
  Deadline traffic must therefore compete for capacity, which is the standard joint XR + eMBB scenario
  (e.g. Aalborg / Nokia, "Performance of Joint XR and Best-Effort eMBB Traffic in 5G-Advanced Networks").

## 3. Load sweep

The sweep is **N_XR = 2, 4, 6, 8** XR UEs per cell. Every point has 20 UEs in total.

| N_XR | XR load | Delay-critical | Voice | FTP3 UEs | Full-buffer UEs |
|---|---|---|---|---|---|
| 2 | 16 Mbps | 4 | 4 | 5 | 5 |
| 4 | 32 Mbps | 4 | 4 | 4 | 4 |
| 6 | 48 Mbps | 4 | 4 | 3 | 3 |
| 8 | 64 Mbps | 4 | 4 | 2 | 2 |

For scale, MU Baseline carries 73–89 Mbps per cell in batch M, and MU PF Greedy 81–99 Mbps.

- The sweep runs from well inside capacity to past it, so each scheduler's XR capacity falls inside it.
- The load points are fixed here, before any scheduler is run on this traffic.

## 4. World, length and drops

The world is unchanged from batch M:

- 21 cells with wrap-around;
- `RadioFidelity.system_level()`; HARQ with 8 processes;
- 30 km/h;
- CSI report period 10 TTIs, report age 4 TTIs;
- MU_MAX_UES 4.

**Length:** 100 TTIs of warm-up, then **1,000 measured TTIs** (0.5 s). That gives about 30 XR frames per
UE and about 12 voice packets per UE.

**Which packets count.** A deadline-flow packet counts if:

- it arrived at or after TTI 100;
- its deadline plus a 10-TTI feedback margin falls inside the run.

This selection depends on arrival times only, never on the scheduler. A handed-over packet is counted once,
in the cell that resolved it.

- A UE with no counted packets is left out of its satisfied fraction.
- Packets still unresolved at the end are reported. They are expected to be zero.

Drops: three disjoint sets, so no result is tuned on the drops it is reported on.

| Drop set | Drops | Used for |
|---|---|---|
| Evaluation | 0–3 (the batch-M drops) | reported results only |
| Training | 100, with N_XR = 4 (the middle of the sweep), 2,000 TTIs | learned schedulers (comparators and ours) |
| Validation | 101, with N_XR = 4 | picking seeds and hyperparameters |

## 5. Schedulers compared

| Scheduler | Kind | Notes |
|---|---|---|
| PF (single-user) | classical | floor |
| MU Baseline | classical, Nokia | as in step 3 |
| MU PF Greedy | classical, Nokia | strongest throughput heuristic |
| **MU M-LWDF** (new) | classical, **deadline-aware** | see below |
| 1LDS-DSACD | learned, Nokia | retrained on this traffic: 3 seeds, the paper's recipe; the seed with the best validation-drop score is evaluated |
| 2LDS-SACD | learned, Nokia | same as 1LDS-DSACD |
| **Our model** | learned | the same training budget rule and seed selection as the learned comparators |

**Seed selection (all learned methods, ours included):** on the validation drop, pick the seed with the
highest XR satisfied fraction; break ties by best-effort geomean.

**MU M-LWDF** (Andrews et al., IEEE Commun. Mag. 2001):

- It is the standard deadline-aware wireless scheduler.
- Metric: a_i x W_i x r_i / R_i, where:
  - W_i: head-of-line delay;
  - a_i = −log(delta_i) / T_i, where T_i is the deadline and delta_i the allowed miss rate;
  - r_i / R_i: the PF ratio.
- It is the MU Baseline pipeline with this metric in place of the PF metric.
- Allowed late shares delta: XR 1e-2, 5QI 82 1e-4, voice 2e-2.
- Best-effort flows keep weight 1, i.e. plain PF. This is the LTE-Sim convention (Piro et al., IEEE Trans.
  Veh. Technol. 2011).
- W_i is measured in seconds, from the arrival slot of the oldest packet with unsent bytes.
- Without it, a reviewer can say we only beat deadline-blind schedulers.

**Retraining the Nokia methods:**

- The Nokia methods keep their own reward (the PF-sum increment). They are deadline-blind by design.
- They are retrained on this traffic so that every learned method has seen the same training traffic.

## 6. Metrics and the win rule (fixed now)

**Primary metrics:**

1. **XR satisfied fraction** at each N_XR, and the **XR capacity** (TR 38.838 definitions, section 2).
2. **Delay-critical on time:** the share of 5QI 82 packets delivered within 9 ms, pooled, with a 95%
   confidence interval; also the share of delay-critical UEs that are satisfied (at least 99% on time).

**Guard metric** (deadlines must not be bought by starving everyone else):

- **Best-effort UE geomean throughput:** the Nokia KPI, computed on FTP3 and full-buffer UEs.
- Also the best-effort q05.

**Secondary metrics:**

- the voice satisfied fraction;
- cell throughput;
- BLER;
- decision time per TTI.

**Win rule:** our model "beats" a scheduler at a load point only if all of these hold:

- a primary metric is better, as the mean over the 4 evaluation drops (paired per drop) by more than 2
  standard errors;
- all 4 drops agree in sign;
- its best-effort geomean is no more than 5% below that scheduler's.

Rules about the claims:

- Results are reported for every load point and every scheduler, wins and losses alike.
- **The headline claim is against the best comparator at each load point**, not against the weakest.

## 7. Implementation (in the freeze commit)

| Item | Where |
|---|---|
| Traffic profile `deadline_v1` and parameter `xr_ues` | `simulator/phase4_temporal_protocol.py` |
| M-LWDF | `schedulers/mlwdf.py`, run as `SCHEDULER=MU_MLWDF` |
| Per-packet deadline metrics | the `deadline` block of the summary in `scripts/diagnostics/link_fidelity_diag.py` |
| Tests | `tests/simulator/test_deadline_v1.py` |

The tests check:

- the nested composition;
- 8 Mbps and 60 fps;
- the size and jitter ranges;
- the 5QI 82 rate;
- determinism;
- the M-LWDF weights.

How to run: `TRAFFIC=deadline_v1 XR_UES=<2|4|6|8>`, with the batch-M settings, `WARMUP=100`,
`INJECTION=1100` and `DRAIN=0`.

## 8. Run order

1. Training of 1LDS-DSACD and 2LDS-SACD (3 seeds each, drop 100), in parallel with the classical schedulers
   on the evaluation drops.
2. Validation runs (drop 101), then seed selection.
3. Evaluation of the selected learned comparators.
4. Our model: trained and evaluated under the same rules.

## 9. Change log after the freeze

**2026-12-11: two simulator corrections, then a full re-run (`deadline_v2` results).**

A realism review of the simulator against the O-RAN downlink workflow (core network -> CU -> DU -> UE) found
two places where the world differed from a real network. Both are fixed for **every** scheduler, ours and the
comparators alike, and every result in this spec is re-run under the corrected world. The traffic, load points,
drops, metrics and win rule are unchanged. Details: `docs/SIMULATOR_STEP6_RLC_HARQ.md`.

1. **RLC segmentation** (`RLC_SEGMENTATION=1`). The packet world allowed one transport block in flight per
   packet, so a 16.7 kB XR frame could be served at most every other slot. A real RLC entity sends segments of
   one SDU in consecutive slots on different HARQ processes (TS 38.322). The switch implements that.
2. **HARQ feedback delay** 2 -> **4 TTIs (2 ms)** (`ACK_DELAY=4`). ECC Report 296 (CEPT, 30 kHz SCS) gives a
   downlink HARQ round-trip time of 2-3 ms for slot-based scheduling (Table 3) and 1.77 ms for DDDSU only with
   2-symbol mini-slots (Table 4). The old 1 ms was below both; 2 ms is the lower end of the slot-based range.

The 10-TTI feedback margin of section 4 still covers the new delay. The results under the old world stay in
`docs/DEADLINE_V1_COMPARATOR_RESULTS.md` for the record; the re-run is reported separately.
