"""Link-level sanity check for the Phase IV temporal world.

Runs PF-scheduled cohorts at the Campaign21 protocol and records, for every
scheduled UE and RBG: the SINR used to pick the MCS, the SINR seen at decode,
the chosen MCS and the transport-block error rate. It also records the
published CQI distribution and how many bytes met their deadline.

Usage::

    python link_fidelity_diag.py <repo> <cells> <cohorts> <out.json>

Environment switches:

* ``FIDELITY``: ``legacy`` (default), ``realistic``, or a comma list of
  RadioFidelity fields to turn on, e.g. ``full_carrier_psd,noise_figure_db=9``.
* ``ORACLE_LA=1``: pick the MCS from the true decode SINR (upper bound).
* ``DEADLINE=N``: protocol deadline in TTIs (default 8, as in Campaign21).
* ``DECODER_LOOP=1``: use the reference per-neighbour interference loop (A/B check).
* ``DROP=k``: random drop index (layout and traffic seeds), default 0.
* ``INJECTION=N``: TTIs with packet arrivals (default 6). Longer runs let OLLA converge.
* ``REPORT_AGE``, ``REPORT_PERIOD``, ``NMSE_DB``, ``SPEED_KMH``: CSI protocol overrides
  (defaults 2, 2, -20, 30 as in Campaign21).
* ``PF_BUFFER_AWARE=1``: PF gives a UE only the RBGs its queue needs.
* ``SCHEDULER``: ``PF`` (default), ``MU_BASELINE``, ``MU_PF_GREEDY``, ``MU_MLWDF`` (deadline-aware) or ``LDS1`` / ``LDS2`` (1LDS / 2LDS actor, needs ``LDS_CHECKPOINT``; ``LDS_EXPERT=1`` runs the 1LDS PF expert).
* ``USERS``: UEs per cell (default 40; Nokia trains with 20 and evaluates with 10).
* ``CACHE_TTIS``: TTIs of all-UE channels kept in GPU memory (default ``auto``: sized from free memory).
* ``CHANNEL_BATCHING``: ``ue`` (bit-exact per-UE draws, default) or ``cell`` (fast batched).
* ``TRAFFIC``: ``legacy`` (default), ``nokia_train``, ``qos_mix`` or ``deadline_v1`` (see ``phase4_temporal_protocol``).
* ``XR_UES=N``: XR UEs per cell for ``deadline_v1`` (the swept load).
  Deadline profiles also get summary ``deadline``: per flow type, packets on time (pooled, Wilson 95% interval)
  and the share of satisfied UEs (docs/EVALUATION_SPEC_DEADLINE_TRAFFIC.md).
  Non-legacy profiles default to DEADLINE=512 (the longest best-effort budget).
* ``HARQ_PROCESSES=N``: HARQ processes per UE (default 1 = stop and wait; NR uses 8).
* ``RLC_SEGMENTATION=1``: several segments of one packet may be in flight on different HARQ processes (real RLC);
  default 0 keeps the legacy one-TB-per-packet rule. ``ACK_DELAY=N``: HARQ feedback delay in TTIs (default 2).
* ``WARMUP=N``: count statistics (on-time bytes, per-UE throughput, link summary) only from TTI N on.
* ``DRAIN=N``: TTIs to run after the last arrival (default: until every deadline has passed).

Per-UE throughput = ACK-confirmed bytes after warm-up / measured time, so full-buffer UEs count too.
Summary ``kpi`` holds Nokia's KPIs (5th percentile, median, geometric mean with zeros replaced by 1 bit/s)
over all UEs and per flow type.
"""
import json
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, sys.argv[1] + '/src')
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
import os
from dataclasses import replace as _replace
import oran_scheduler.simulator.phase4_joint_world as JW
from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity, parse_fidelity


FIDELITY = parse_fidelity(os.environ.get('FIDELITY', 'legacy'))

ORACLE = os.environ.get('ORACLE_LA') == '1'
TRAFFIC = os.environ.get('TRAFFIC', 'legacy')
XR_UES = int(os.environ.get('XR_UES', '0'))
DEADLINE = int(os.environ.get('DEADLINE', '8' if TRAFFIC == 'legacy' else '512'))
WARMUP = int(os.environ.get('WARMUP', '0'))
HARQ_PROCESSES = int(os.environ.get('HARQ_PROCESSES', '1'))
INJECTION = int(os.environ.get('INJECTION', '6'))
# Which random drop (UE layout + traffic) to run; parallel processes with
# different DROP values together cover several drops.
DROP = int(os.environ.get('DROP', '0'))
REPORT_AGE = int(os.environ.get('REPORT_AGE', '2'))
REPORT_PERIOD = int(os.environ.get('REPORT_PERIOD', '2'))
NMSE_DB = float(os.environ.get('NMSE_DB', '-20'))
SPEED_KMH = float(os.environ.get('SPEED_KMH', '30'))
CHANNEL_BATCHING = os.environ.get('CHANNEL_BATCHING', 'ue')
# Baseline scheduler: PF (single-user), MU_BASELINE or MU_PF_GREEDY (the anchor paper's MU-MIMO comparators).
SCHEDULER = os.environ.get('SCHEDULER', 'PF')
MU_MAX_UES = int(os.environ.get('MU_MAX_UES', '4'))
# HARQ feedback delay in TTIs (transmission to the TTI the ACK/NACK is usable) and RLC-style segmentation
# (several segments of one packet in flight at once); see docs/SIMULATOR_STEP6_RLC_HARQ.md.
ACK_DELAY = int(os.environ.get('ACK_DELAY', '2'))
RLC_SEGMENTATION = os.environ.get('RLC_SEGMENTATION', '0') == '1'
if SCHEDULER not in ('PF', 'MU_BASELINE', 'MU_PF_GREEDY', 'MU_MLWDF', 'LDS1', 'LDS2'):
    raise ValueError(f'Unknown SCHEDULER {SCHEDULER!r}')
# LDS1: a trained 1LDS actor (scripts/train_1lds_ppo.py checkpoint), run greedily as in the paper.
LDS_CHECKPOINT = os.environ.get('LDS_CHECKPOINT', '')
POLICY = None
if SCHEDULER == 'LDS2':
    from oran_scheduler.schedulers.two_lds_temporal import TwoLDSActor, TwoLDSPolicy
    _actor = TwoLDSActor().to('cuda:0')
    _actor.load_state_dict(torch.load(LDS_CHECKPOINT, map_location='cuda:0')['actor'])
    _actor.eval()
    POLICY = TwoLDSPolicy(_actor, greedy=True)
if SCHEDULER == 'LDS1':
    from oran_scheduler.rl.ppo_actor import OneLDSPPOActor, OneLDSPPOActorConfig
    from oran_scheduler.schedulers.one_lds_temporal import OneLDSPolicy
    if os.environ.get('LDS_EXPERT') == '1':     # the 1LDS PF expert itself (no actor), as a diagnostic baseline
        POLICY = OneLDSPolicy(None, greedy=True, with_expert=False, follow_expert=True)
    else:
        _actor = OneLDSPPOActor(OneLDSPPOActorConfig()).to('cuda:0')
        _actor.load_state_dict(torch.load(LDS_CHECKPOINT, map_location='cuda:0')['actor'])
        _actor.eval()
        POLICY = OneLDSPolicy(_actor, greedy=True)
USERS = int(os.environ.get('USERS', '40'))
PF_BUFFER_AWARE = os.environ.get('PF_BUFFER_AWARE') == '1'
CACHE_TTIS = os.environ.get('CACHE_TTIS', 'auto')
CACHE_TTIS = CACHE_TTIS if CACHE_TTIS == 'auto' else int(CACHE_TTIS)
if ORACLE:
    # Upper bound: link adaptation sees the true decode SINR (perfect, non-causal knowledge).
    _finalize = JW.finalize_causal_whole_grant_links

    def _oracle(*, plan, outcome, **kw):
        bands = tuple(_replace(b, predicted_sinr=a[:1].clone()) for b, a in zip(plan.bands, outcome.band_sinrs))
        return _finalize(plan=_replace(plan, bands=bands), outcome=outcome, **kw)
    JW.finalize_causal_whole_grant_links = _oracle

cells = int(sys.argv[2]) if len(sys.argv) > 2 else 21
cohorts = int(sys.argv[3]) if len(sys.argv) > 3 else 1
protocol = TemporalProtocol(active_cells=cells, users=USERS, prbs=18, injection=INJECTION, deadline=DEADLINE, ack_delay=ACK_DELAY,
                            report_age=REPORT_AGE, report_period=REPORT_PERIOD, missing=.05,
                            nmse_db=NMSE_DB, speed_kmh=SPEED_KMH,
                            packet_bytes=128, arrival_probability=.35, traffic=TRAFFIC,
                            harq_processes=HARQ_PROCESSES, xr_ues=XR_UES,
                            rlc_segmentation=RLC_SEGMENTATION)
DRAIN = int(os.environ.get('DRAIN', str(protocol.total - protocol.injection)))
RUN_TTIS = min(protocol.total, protocol.injection + DRAIN)
if not 0 <= WARMUP < RUN_TTIS:
    raise SystemExit('WARMUP must lie inside the run')
TTI_S = 0.0005
prices = torch.zeros(21, 43, dtype=torch.float64)
rows, rates_seen, outcome = [], [], defaultdict(float)
confirmed = defaultdict(float)   # global UE -> ACK-confirmed bytes after warm-up (follows the UE across handovers)
handover_stats = []
i_seen, olla_stats = [], []
now = {'tti': 0}
# Per-packet deadline ledger: global UE -> [on time, late or dropped, unresolved] packet counts.
deadline_ue = defaultdict(lambda: [0, 0, 0])
DEADLINE_MARGIN = 10      # TTIs after a deadline for the late verdict (HARQ feedback) to reach the ledger


def collect_deadline_packets(world):
    """Count packets of deadline flows (budget < 512 TTIs) that arrived after the warm-up and whose
    deadline (plus a feedback margin) falls inside the run, so the selection depends on arrival times only.
    A handed-over packet is counted once, in the cell that resolved it."""
    for c in range(cells):
        for row in world.net.cells[c].world.packet_world.records():
            o = row.offer
            if (row.handed_out_tti is not None or o.deadline_tti is None or o.arrival_tti < WARMUP
                    or o.deadline_tti + DEADLINE_MARGIN >= RUN_TTIS):
                continue
            if row.timely_completion_ack_tti is not None:
                verdict, when = 0, row.final_decode_tti
            elif row.failed_original_tti is not None:
                verdict, when = 1, row.failed_original_tti
            else:
                verdict, when = 2, RUN_TTIS - 1
            g = world.owner_at(c, o.ue_index, when)
            if g is None:
                continue
            kind = protocol.flow_type(g % USERS)
            if kind is None or kind.pdb_ttis >= 512:
                continue
            deadline_ue[g][verdict] += 1


def db(x):
    return 10 * torch.log10(x.clamp_min(1e-12))


def retry_globals(cid, retries):
    """Physical UE ids with a pending HARQ retransmission in this cell."""
    mapping = now['map'][cid]
    return {mapping[r.ue_index] for r in retries if r.ue_index in mapping}


def observer(cid, tx, received, links, retries):
    for band, actual in zip(tx.bands, received.band_sinrs):
        for pos, cand in enumerate(band.candidate_positions):
            idx = torch.nonzero(band.layer_ue_position == pos).flatten()
            pred = band.predicted_sinr.index_select(-1, idx)
            act = actual.index_select(-1, idx)
            link = links.get(cand)
            olla_db = getattr(now.get('net'), 'last_olla_offsets', {}).get(cid, {}).get(cand, 0.0)
            # CSI age in TTIs of the report this grant used (-1 = no report ever delivered).
            held = int(now['radio'].report_tti_by_ue[tx.candidate_ues[cand]])
            age = -1 if held < 0 else now['tti'] - held
            rows.append(dict(tti=now['tti'], cell=cid, rbg=band.rbg_index, olla_db=olla_db,
                             retx=cand in {k for k in range(len(tx.candidate_ues))
                                           if tx.candidate_ues[k] in retry_globals(cid, retries)}, group=len(band.candidate_positions),
                             layers=int(idx.numel()), csi_age=age, pred_db=float(db(pred).mean()), act_db=float(db(act).mean()),
                             mcs=None if link is None else link.mcs_index,
                             tbler=None if link is None else link.tbler))


def link_windows(rows):
    """Link quality per 10-TTI window, to see whether OLLA converges.

    Only first transmissions with a valid report count: that is what OLLA
    targets. Residual = predicted SINR - OLLA offset - actual SINR.
    """
    window = defaultdict(list)
    for r in rows:
        if r['tbler'] is not None and r['pred_db'] > -100 and not r['retx']:
            window[r['tti'] // 10].append(r)
    return [dict(ttis=f'{10*k}-{10*k+9}', grants=len(v),
                 tbler=round(sum(r['tbler'] for r in v) / len(v), 3),
                 median_mcs=float(torch.tensor([float(r['mcs']) for r in v]).median()),
                 residual_db_median=round(float(torch.tensor(
                     [r['pred_db'] - r['olla_db'] - r['act_db'] for r in v]).median()), 2))
            for k, v in sorted(window.items())]


OUT = sys.argv[4] if len(sys.argv) > 4 else 'sim_diag.json'


ROWS_EVERY = int(os.environ.get('PARTIAL_ROWS_EVERY', 500))   # TTIs between full grant-record dumps


def _write_json(path, obj):
    with open(path + '.tmp', 'w') as fh:
        json.dump(obj, fh)
    os.replace(path + '.tmp', path)


def save_core(k, t, final=False):
    """Small crash-safe record of the results that exist only in memory: per-UE confirmed bytes, outcomes by
    class, handover and OLLA statistics. Enough to rebuild the throughput KPIs if the summary step fails."""
    _write_json(OUT + '.core.json', dict(cohort=k, tti_done=t, final=final, seconds=round(time.time() - t0),
                                         confirmed={str(g): v for g, v in confirmed.items()}, outcome=dict(outcome),
                                         handover=handover_stats, olla=olla_stats,
                                         live_handover_log=getattr(world, 'handover_log', None)))


def save_partial(k, t):
    """Write what we have so far, so a killed job loses at most 10 TTIs of results. The full grant records
    grow to hundreds of MB on long runs, so they are rewritten only every ROWS_EVERY TTIs."""
    save_core(k, t)
    last_window = link_windows([r for r in rows if r['tti'] > t - 10])
    if (t + 1) % ROWS_EVERY == 0:
        partial = dict(cohort=k, tti_done=t, seconds=round(time.time() - t0), by_10tti=link_windows(rows),
                       timely_bytes=outcome['timely'], failed_bytes=outcome['failed'])
        _write_json(OUT + '.partial.json', dict(summary=partial, rows=rows))
    last = last_window[-1] if last_window else {}
    print(f'cohort {k} tti {t} {round(time.time() - t0)}s last window {last}', flush=True)


t0 = time.time()
for k in range(cohorts):
    world = TemporalWorld(protocol, layout_seed=27111901 + DROP + k, cohort_seed=91000 + DROP + k, prices=prices,
                          version=0, device='cuda:0', fidelity=FIDELITY, pf_buffer_aware=PF_BUFFER_AWARE, mu_max_ues=MU_MAX_UES,
                          radio_options=dict(channel_batching=CHANNEL_BATCHING, cache_ttis=CACHE_TTIS))
    world.net.post_decode_observer = observer
    if os.environ.get('DECODER_LOOP') == '1':   # reference per-neighbour loop, for A/B checks
        world.net.decoder_options = {}
    now['net'] = world.net
    now['radio'] = world.radio
    now['map'] = {c: world.net.cells[c].global_ue_by_local for c in range(cells)}
    for t in range(RUN_TTIS):
        now['tti'] = t
        world.radio.publish(t)
        rates_seen.append(world.radio.rates.flatten().cpu())
        if world.radio.interference is not None and t % protocol.report_period == 0:
            i_seen.append((world.radio.interference / world.radio.noise).flatten().cpu())
        tr, _, _ = world.policy_step(SCHEDULER, POLICY, greedy=True, record=False)
        if t % 10 == 9:
            save_partial(k, t)
        if t < WARMUP:
            continue
        for c in range(cells if t < protocol.injection else 0):   # throughput: traffic window only
            nxt = tr.next_public[c] if tr.next_public is not None else None
            if nxt is not None:
                events = [e for e in nxt.packets.new_public_events if e.kind == 'confirmed_range']
                if events:
                    offers = world.net.cells[c].world.packet_world.event_offers(events)
                    for e in events:
                        g = world.owner_at(c, offers[e.packet_id].ue_index, t + 1)
                        confirmed[g] += e.end - e.start
        for c in range(cells):
            cell = tr.cells[c]
            tim, fail = getattr(cell, 'timely_by_ue', ()) or (), getattr(cell, 'failed_by_ue', ()) or ()
            outcome['timely'] += sum(tim)
            outcome['failed'] += sum(fail)
            for u, (a, b) in enumerate(zip(tim, fail)):
                outcome[f'timely_c{protocol.class_for(u % USERS)}'] += a
                outcome[f'failed_c{protocol.class_for(u % USERS)}'] += b
    collect_deadline_packets(world)
    if world.handover:
        log = world.handover_log
        # Ping-pong: back to the cell it left within 1 s (3GPP TR 36.839 style).
        back = {}
        pingpong = 0
        for h in log:
            last = back.get(h['ue'])
            if last is not None and h['target'][0] == last[0] and h['trigger_tti'] - last[1] <= 2000:
                pingpong += 1
            back[h['ue']] = (h['source'][0], h['import_tti'])
        handover_stats.append(dict(
            completed=len(log), postponed_no_free_slot=world.handover_postponed,
            in_transit_at_end=len(world.in_transit), pingpong_within_1s=pingpong,
            per_ue_per_second=round(len(log) / (cells * USERS) / (RUN_TTIS * TTI_S), 4),
            forwarded_packets_mean=round(sum(h['forwarded_packets'] for h in log) / max(1, len(log)), 2),
            ues_handed_over=len({h['ue'] for h in log}), log=log))
    if world.net.olla is not None:
        olla = world.net.olla
        olla_stats.append(dict(acks=olla.acks, nacks=olla.nacks,
                               offsets=list(olla.offset_db.values())))
    print(f'cohort {k} done {time.time() - t0:.0f}s', flush=True)

save_core(cohorts - 1, RUN_TTIS - 1, final=True)
measured_rows = rows
rows = [r for r in rows if r['tti'] >= WARMUP]
rates = torch.cat(rates_seen)
tb = defaultdict(list)
for r in rows:
    tb[(r['cell'], r['mcs'])].append(r)
pred = torch.tensor([r['pred_db'] for r in rows])
act = torch.tensor([r['act_db'] for r in rows])
tbler = torch.tensor([r['tbler'] for r in rows if r['tbler'] is not None])
mcs = torch.tensor([r['mcs'] for r in rows if r['mcs'] is not None])
group = torch.tensor([r['group'] for r in rows])
# numpy: torch.quantile refuses inputs above 2**24 elements (long runs); same linear interpolation.
q = lambda x: [round(float(v), 2) for v in np.quantile(x.float().cpu().numpy(), [.05, .25, .5, .75, .95])]
summary = dict(
    seconds=round(time.time() - t0), cells=cells, cohorts=cohorts, ue_rbg_grants=len(rows),
    predicted_sinr_db_q05_25_50_75_95=q(pred), actual_sinr_db_q05_25_50_75_95=q(act),
    overestimate_db_q05_25_50_75_95=q(pred - act),
    mcs_q05_25_50_75_95=q(mcs), mcs_hist={int(m): int((mcs == m).sum()) for m in mcs.unique()},
    tbler_mean=round(float(tbler.mean()), 3), tbler_q05_25_50_75_95=q(tbler),
    frac_grants_tbler_gt_0p5=round(float((tbler > .5).float().mean()), 3),
    ues_per_rbg_hist={int(g): int((group == g).sum()) for g in group.unique()},
    cqi_proxy_bits_per_re_q05_25_50_75_95=q(rates), cqi_frac_at_or_above_8=round(float((rates >= 7.99).float().mean()), 3),
    timely_bytes=outcome['timely'], failed_bytes=outcome['failed'],
    oracle_la=ORACLE, deadline_ttis=[protocol.deadline_for(u) for u in range(3)],
    timely_fraction_by_class=[round(outcome[f'timely_c{k}'] / max(1., outcome[f'timely_c{k}'] + outcome[f'failed_c{k}']), 4) for k in range(3)],
    timely_fraction_of_resolved=round(outcome['timely'] / max(1., outcome['timely'] + outcome['failed']), 4),
    fidelity=FIDELITY.__dict__,
    power_per_subcarrier_w=world.radio.power, noise_per_subcarrier_w=world.radio.noise,
)
summary['by_10tti'] = link_windows(measured_rows)
summary.update(ack_delay=ACK_DELAY, rlc_segmentation=RLC_SEGMENTATION, xr_ues=XR_UES, scheduler=SCHEDULER, lds_checkpoint=LDS_CHECKPOINT, mu_max_ues=MU_MAX_UES, harq_processes=HARQ_PROCESSES, traffic=TRAFFIC, warmup_ttis=WARMUP, run_ttis=RUN_TTIS, injection_ttis=protocol.injection)
if TRAFFIC != 'legacy':
    # Best-effort flows (class 2) "fail" mostly by queue overflow of full-buffer chunks, which says nothing
    # about deadlines. On-time statistics for these profiles use the deadline classes only.
    deadline_classes = sorted({protocol.class_for(u) for u in range(USERS)
                               if protocol.deadline_for(u) < 512})
    timely = sum(outcome[f'timely_c{k}'] for k in deadline_classes)
    failed = sum(outcome[f'failed_c{k}'] for k in deadline_classes)
    summary['deadline_classes'] = deadline_classes
    summary['timely_fraction_deadline_classes'] = round(timely / max(1., timely + failed), 4)


def nokia_kpis(mbps):
    """5th percentile, median and geometric mean (zeros -> 1 bit/s, as in the Nokia paper), Mbit/s."""
    x = torch.tensor(mbps, dtype=torch.float64)
    geo = torch.exp(torch.log(x.clamp_min(1e-6)).mean())
    return dict(ues=len(mbps), q05=round(float(torch.quantile(x, .05)), 4),
                median=round(float(torch.quantile(x, .5)), 4), geomean=round(float(geo), 4),
                mean=round(float(x.mean()), 4))


seconds = (min(RUN_TTIS, protocol.injection) - WARMUP) * TTI_S
if seconds > 0:
    per_ue = {(c, u): 8 * confirmed[c * USERS + u] / seconds / 1e6 for c in range(cells) for u in range(USERS)}
    kinds = defaultdict(list)
    for (c, u), v in per_ue.items():
        kind = protocol.flow_type(u)
        kinds['all'].append(v)
        kinds[kind.name if kind else f'class{u % 3}'].append(v)
    if 'ftp3' in kinds or 'full_buffer' in kinds:
        kinds['best_effort'] = kinds.get('ftp3', []) + kinds.get('full_buffer', [])
    summary['kpi'] = {name: nokia_kpis(v) for name, v in kinds.items()}
    summary['kpi']['cell_throughput_mbps_mean'] = round(sum(per_ue.values()) / cells, 3)
    summary['ue_throughput_mbps'] = {f'{c}:{u}': round(v, 4) for (c, u), v in per_ue.items()}
# Satisfied UE: at least this share of its packets on time (TR 38.838 XR 99%; VoIP 98%; others 99%).
SATISFIED_AT = {'xr_cg': .99, 'voip': .98}


def wilson(k, n, z=1.96):
    if n == 0:
        return [float('nan'), float('nan')]
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / d
    return [round(mid - half, 5), round(mid + half, 5)]


if deadline_ue:
    by_kind = defaultdict(list)
    for g, counts in deadline_ue.items():
        by_kind[protocol.flow_type(g % USERS).name].append((g, counts))
    summary['deadline'] = {}
    for name, items in sorted(by_kind.items()):
        on, late, open_ = (sum(c[i] for _, c in items) for i in range(3))
        n = on + late + open_
        need = SATISFIED_AT.get(name, .99)
        shares = [c[0] / max(1, sum(c)) for _, c in items if sum(c) > 0]
        summary['deadline'][name] = dict(
            ues=len(shares), packets=n, on_time=on, late=late, unresolved=open_,
            on_time_fraction=round(on / max(1, n), 5), on_time_ci95=wilson(on, n),
            satisfied_threshold=need, satisfied_fraction=round(sum(x >= need for x in shares) / max(1, len(shares)), 4),
            per_ue_on_time_q05_50=[round(float(v), 4) for v in np.quantile(shares, [.05, .5])] if shares else [])
    summary['deadline_per_ue'] = {str(g): c for g, c in deadline_ue.items()}
if handover_stats:
    summary['handover'] = handover_stats
if i_seen:
    inr = torch.cat(i_seen)
    summary['measured_interference_over_noise_db_q05_25_50_75_95'] = q(10 * torch.log10(inr.clamp_min(1e-12)))
if olla_stats:
    offs = torch.tensor([o for s in olla_stats for o in s['offsets']] or [0.])
    summary['olla'] = dict(acks=sum(s['acks'] for s in olla_stats), nacks=sum(s['nacks'] for s in olla_stats),
                           offset_db_q05_25_50_75_95=q(offs))
print(json.dumps(summary, indent=1))
json.dump(dict(summary=summary, rows=rows), open(OUT, 'w'))
