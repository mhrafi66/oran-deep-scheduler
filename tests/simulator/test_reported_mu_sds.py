"""Reported-CSI MU-MIMO SDS: the score function matches the transmit path, and both SDS rules."""
from types import SimpleNamespace

import pytest
import torch

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.schedulers.reported_mu_sds import reported_layer_sinr, reported_sds, score_reported_sets
from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report
from oran_scheduler.simulator.phase4_radio_fidelity import quantize_to_cqi_table


def random_report(ues=6, rx=4, tx=16, seed=3):
    g = torch.Generator().manual_seed(seed)
    def cn(*shape):
        return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
    snap = cn(1, ues, 18, rx, tx) * 1e-4
    # Effective channels: the top-2 right singular directions of each snapshot, scaled by their gains.
    _u, s, vh = torch.linalg.svd(snap)
    eff = s[..., :2, None].to(snap.dtype) * vh[..., :2, :]
    rank = torch.tensor([[2, 1, 2, 1, 1, 2]])[:, :ues]
    interference = torch.rand(ues, 18, generator=g) * 1e-12
    return SimpleNamespace(csi_snapshot=snap, effective_channels=eff, recommended_rank=rank), interference


def test_layer_sinr_matches_the_transmit_plan():
    """Same RZF, power split and MRC SINR as freeze_transmitter_from_report, on mixed-rank sets."""
    csi, interference = random_report()
    power, noise = 2.0, 1e-12
    sets = [[0, 1, 2], [3], [1, 4, 5, 0], [2, 5]]
    alloc = torch.full((8, 18), -1, dtype=torch.long)
    for b, members in enumerate(sets):
        alloc[:len(members), b] = torch.tensor(members)
    plan = freeze_transmitter_from_report(
        allocation=CellAllocation(alloc), candidate_ues=torch.arange(6), reported_csi=csi, report_tti=0,
        decision_tti=1, subcarriers_per_rbg=12, serving_cell_index=0, tx_power_w=power,
        noise_power_w=noise, reported_interference_w=interference)
    ues = torch.full((len(sets), 4), -1, dtype=torch.long)
    for i, members in enumerate(sets):
        ues[i, :len(members)] = torch.tensor(members)
    sinr, active = reported_layer_sinr(
        snapshot=csi.csi_snapshot[0], effective=csi.effective_channels[0], rank=csi.recommended_rank[0],
        interference=interference, power=power, noise=noise, ues=ues, rbgs=torch.arange(len(sets)))
    for i, band in enumerate(plan.bands):
        expected = band.predicted_sinr[0, 0]
        got = sinr[i][active[i]]
        assert torch.allclose(got, expected, rtol=2e-3), (i, got, expected)


def test_score_applies_olla_and_the_cqi_table():
    csi, interference = random_report()
    snap, eff, rank = csi.csi_snapshot[0], csi.effective_channels[0], csi.recommended_rank[0]
    ues, rbgs = torch.tensor([[0, 1, -1]]), torch.tensor([5])
    backoff = torch.tensor([3., 0., 0., 0., 0., 0.])
    data_re = torch.full((18,), 144.)
    bits = score_reported_sets(snapshot=snap, effective=eff, rank=rank, interference=interference,
                               backoff_db=backoff, power=2., noise=1e-12, data_re=data_re, ues=ues, rbgs=rbgs)
    sinr, _ = reported_layer_sinr(snapshot=snap, effective=eff, rank=rank, interference=interference,
                                  power=2., noise=1e-12, ues=ues, rbgs=rbgs)
    ue0 = torch.log2(1 + sinr[0, :2] * 10 ** -0.3).sum()
    ue1 = torch.log2(1 + sinr[0, 2])
    assert torch.isclose(bits[0, 0], quantize_to_cqi_table(ue0, 2) * 144)
    assert torch.isclose(bits[0, 1], quantize_to_cqi_table(ue1, 1) * 144)
    assert bits[0, 2] == 0


def toy_score(table):
    """Each member's bits = table[ue] / number of members (a crowding penalty)."""
    def score(ues, rbgs):
        valid = ues >= 0
        per = torch.tensor(table, dtype=torch.float32)[ues.clamp_min(0)]
        n = valid.sum(1, keepdim=True).clamp_min(1)
        crowd = torch.where(n > 1, 0.6 * n, torch.ones_like(n, dtype=torch.float32))
        return torch.where(valid, per * n / crowd, torch.zeros_like(per))
    return score


def run(mode, **kw):
    first = torch.full((8, 18), -1, dtype=torch.long)
    first[0, :3] = torch.tensor([0, 1, 2])
    args = dict(mode=mode, first_layer=first, candidates=[0, 1, 2, 3, 4],
                candidate_ok={u: True for u in range(5)}, edge_ok=torch.ones(5, 18, dtype=torch.bool),
                growable=torch.tensor([True, True, False] + [False] * 15),
                rank={u: 1 for u in range(5)}, average={0: 1., 1: 1., 2: 1., 3: 10., 4: .05},
                need_bits={u: float('inf') for u in range(5)}, score=toy_score([10., 10., 10., 1., 2.]), max_ues=3)
    args.update(kw)
    return reported_sds(**args)


def test_baseline_takes_the_first_improving_candidate_and_pf_greedy_the_best_pf():
    # With the toy score, adding any UE to a 1-UE RBG raises the total (2 members x 1/0.6...).
    base, greedy = run('baseline'), run('pf_greedy')
    assert base[1, 0] == 1                 # first improving in PF order (0 is already there)
    assert greedy[1, 0] == 4               # largest PF sum metric: UE 4 has the smallest average
    assert base[0, 2] == 2 and bool((base[1:, 2] == -1).all())   # RBG 2 is not growable
    assert bool((base[:, 3:] == -1).all())


def test_sds_respects_buffer_validity_and_eligibility():
    out = run('baseline', candidate_ok={0: True, 1: False, 2: True, 3: True, 4: True},
              need_bits={0: float('inf'), 1: 0., 2: 0., 3: float('inf'), 4: float('inf')})
    assert out[1, 0] == 3                  # 1 is not eligible, 2 has no data left
    edge = torch.ones(5, 18, dtype=torch.bool)
    edge[3, 0] = False
    out = run('baseline', candidate_ok={0: True, 1: False, 2: False, 3: True, 4: True}, edge_ok=edge)
    assert out[1, 0] == 4                  # 3 has no valid CSI on RBG 0
    with pytest.raises(ValueError):
        run('nonsense')


def test_sds_stops_when_nothing_improves():
    flat = lambda ues, rbgs: torch.where(ues >= 0, 1.0 / (ues >= 0).sum(1, keepdim=True), torch.zeros(ues.shape))
    out = run('pf_greedy', score=flat)     # sum stays 1, so no UE is ever added
    assert bool((out[1:] == -1).all())


def test_rbgs_with_shared_retransmissions_are_kept():
    first = torch.full((8, 18), -1, dtype=torch.long)
    first[0, :3] = torch.tensor([0, 1, 2])
    first[1, 0] = 3                        # two co-scheduled UEs retransmitting on RBG 0
    out = run('baseline', first_layer=first, growable=torch.tensor([True, True, True] + [False] * 15))
    assert out[:, 0].tolist() == first[:, 0].tolist()
    assert out[1, 1] >= 0                  # RBG 1 still grows
