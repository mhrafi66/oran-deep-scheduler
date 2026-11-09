import pytest
from oran_scheduler.rl.phase6_r_heldout_metrics import paired_row, summarize_pairs

A='a'*64
B='b'*64

def physical(seed=42, offered=24, delivered=24):
    return dict(seed=seed, packet_bytes_per_offer=offered//3,
                offered_original_bytes=offered, timely_original_bytes=delivered,
                failed_original_bytes=offered-delivered,
                acks=3 if delivered else 0, nacks=0 if delivered else 3,
                physical_ttis=10)

def test_valid_pair_and_aggregate():
    rows = [
        paired_row(0, baseline=physical(10,24,0), trained=physical(10,24,24),
                   base_sha256=A, trained_sha256=B),
        paired_row(1, baseline=physical(11,48,48), trained=physical(11,48,24),
                   base_sha256=A, trained_sha256=B),
    ]
    summary = summarize_pairs(rows)
    assert summary['total']['offered_bytes'] == 72
    assert summary['total']['trained_timely_bytes'] == 48
    assert summary['total']['baseline_timely_bytes'] == 48
    assert (summary['total']['trained_wins'],summary['total']['trained_losses']) == (1,1)
    assert set(summary['by_packet_bytes']) == {'8','16'}

def test_reject_mismatched_radio_conditions():
    with pytest.raises(ValueError, match='identical scenario'):
        paired_row(0, baseline=physical(10), trained=physical(11),
                   base_sha256=A, trained_sha256=B)

def test_reject_unclosed_original_ledger():
    bad = physical()
    bad['failed_original_bytes'] = 8
    with pytest.raises(ValueError, match='ledger'):
        paired_row(0, baseline=physical(), trained=bad,
                   base_sha256=A, trained_sha256=B)

def test_reject_unmatched_checkpoint():
    with pytest.raises(ValueError, match='differ'):
        paired_row(0, baseline=physical(), trained=physical(),
                   base_sha256=A, trained_sha256=A)

def test_reject_duplicate_indices_and_seeds():
    row = paired_row(0, baseline=physical(), trained=physical(),
                     base_sha256=A, trained_sha256=B)
    with pytest.raises(ValueError, match='consecutive'):
        summarize_pairs([row,row])
    another = paired_row(1, baseline=physical(), trained=physical(),
                         base_sha256=A, trained_sha256=B)
    with pytest.raises(ValueError, match='seed reuse'):
        summarize_pairs([row,another])

def test_reject_mixed_checkpoint_evaluations():
    row = paired_row(0, baseline=physical(), trained=physical(),
                     base_sha256=A, trained_sha256=B)
    other = paired_row(1, baseline=physical(55), trained=physical(55),
                       base_sha256='c'*64, trained_sha256=B)
    with pytest.raises(ValueError, match='Mixed'):
        summarize_pairs([row,other])
