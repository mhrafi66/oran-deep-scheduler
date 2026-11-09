"""Matched-seed, read-only evaluation summaries for Architecture R.

NOT a PF comparison. Both candidates use the same restricted one-cell
Sionna scenario and randomized actor sampling. No evaluation result from
this module is a claim of outperformance or deployment generalization.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

POLICIES = ('baseline_5e1', 'trained_5e2')


def paired_row(index: int, *, baseline: Mapping, trained: Mapping,
               base_sha256: str, trained_sha256: str) -> dict:
    if type(index) is not int or index < 0:
        raise ValueError('Invalid episode index')
    if any(len(x) != 64 or any(c not in '0123456789abcdef' for c in x)
           for x in (base_sha256, trained_sha256)):
        raise ValueError('Require lowercase SHA256 checkpoint identities')
    if base_sha256 == trained_sha256:
        raise ValueError('Baseline and trained checkpoint must differ')
    if (baseline['seed'], baseline['packet_bytes_per_offer'],
        baseline['offered_original_bytes']) != (
        trained['seed'], trained['packet_bytes_per_offer'],
        trained['offered_original_bytes']):
        raise ValueError('Compared policies must see identical scenario and offered demand')
    offered = int(baseline['offered_original_bytes'])
    packet = int(baseline['packet_bytes_per_offer'])
    if offered <= 0 or packet <= 0 or offered != 3 * packet:
        raise ValueError('Expected the controlled three-packet evaluation contract')
    def check(d):
        delivered = int(d['timely_original_bytes'])
        failed = int(d['failed_original_bytes'])
        if not 0 <= delivered <= offered or failed < 0 or delivered + failed != offered:
            raise ValueError('Original packet-byte ledger does not close')
        if int(d['acks']) < 0 or int(d['nacks']) < 0:
            raise ValueError('Invalid ACK/NACK accounting')
        if int(d['physical_ttis']) != 10:
            raise ValueError('Unexpected physical TTI count')
    check(baseline)
    check(trained)
    return {
        'episode_index': index,
        'scenario_seed': int(baseline['seed']),
        'packet_bytes_per_offer': packet,
        'offered_bytes': offered,
        'baseline_timely_bytes': int(baseline['timely_original_bytes']),
        'trained_timely_bytes': int(trained['timely_original_bytes']),
        'baseline_failed_bytes': int(baseline['failed_original_bytes']),
        'trained_failed_bytes': int(trained['failed_original_bytes']),
        'baseline_acks': int(baseline['acks']),
        'trained_acks': int(trained['acks']),
        'baseline_nacks': int(baseline['nacks']),
        'trained_nacks': int(trained['nacks']),
        'gain_timely_bytes': int(trained['timely_original_bytes']) - int(baseline['timely_original_bytes']),
        'baseline_checkpoint_sha256': base_sha256,
        'trained_checkpoint_sha256': trained_sha256,
    }


def summarize_pairs(rows: Iterable[Mapping]) -> dict:
    data = sorted([dict(x) for x in rows], key=lambda x: x['episode_index'])
    if not data:
        raise ValueError('At least one paired scenario is required')
    if [x['episode_index'] for x in data] != list(range(len(data))):
        raise ValueError('Paired scenario indices must be consecutive from zero')
    if len({x['scenario_seed'] for x in data}) != len(data):
        raise ValueError('Scenario seed reuse detected')
    if any((x['baseline_checkpoint_sha256'], x['trained_checkpoint_sha256']) !=
           (data[0]['baseline_checkpoint_sha256'], data[0]['trained_checkpoint_sha256'])
           for x in data):
        raise ValueError('Mixed checkpoint versions in evaluation data')
    def tally(group):
        offered = sum(int(x['offered_bytes']) for x in group)
        baseline = sum(int(x['baseline_timely_bytes']) for x in group)
        trained = sum(int(x['trained_timely_bytes']) for x in group)
        wins = sum(x['gain_timely_bytes'] > 0 for x in group)
        losses = sum(x['gain_timely_bytes'] < 0 for x in group)
        return {
            'scenarios': len(group), 'offered_bytes': offered,
            'baseline_timely_bytes': baseline, 'trained_timely_bytes': trained,
            'baseline_delivery_fraction': baseline / offered,
            'trained_delivery_fraction': trained / offered,
            'gain_timely_bytes': trained - baseline,
            'trained_wins': wins, 'ties': len(group) - wins - losses,
            'trained_losses': losses,
        }
    grouped = defaultdict(list)
    for x in data:
        grouped[str(x['packet_bytes_per_offer'])].append(x)
    return {
        'evaluation': 'matched-unseen-seed-one-active-cell-stationary-phy',
        'claim_limit': 'No PF baseline, no multiuser contention, no demonstration of generalization',
        'base_checkpoint_sha256': data[0]['baseline_checkpoint_sha256'],
        'trained_checkpoint_sha256': data[0]['trained_checkpoint_sha256'],
        'total': tally(data),
        'by_packet_bytes': {k: tally(v) for k, v in sorted(grouped.items(), key=lambda x: int(x[0]))},
    }
