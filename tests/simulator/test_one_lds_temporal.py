"""1LDS for the temporal world: features, masks, the PF expert and the PPO reward indicator."""
import pytest
import torch

from oran_scheduler.schedulers.one_lds_temporal import (
    NO_ALLOCATION, STATE_SIZE, layer_rewards, layer_state, one_lds_schedule, precoder_cross_correlation,
    static_candidate_features)

K, M = 10, 18


def test_precoder_cross_correlation():
    eff = torch.zeros(1, K, M, 2, 4, dtype=torch.complex64)
    eff[0, 0, :, 0, 0] = 2.0              # UE 0: rank 1 along antenna 0
    eff[0, 1, :, 0, 1] = 1.0              # UE 1: orthogonal to UE 0
    eff[0, 2, :, 0, 0] = 1j               # UE 2: same direction as UE 0 (phase ignored)
    eff[0, 3, :, 0, 0] = 1.0              # UE 3: rank 2 spanning antennas 0 and 1
    eff[0, 3, :, 1, 1] = 1.0
    rank = torch.tensor([[1, 1, 1, 2] + [0] * 6])
    kappa = precoder_cross_correlation(eff, rank)
    assert kappa.shape == (1, M, K, K)
    assert torch.allclose(kappa[0, :, 0, 1], torch.zeros(M))
    assert torch.allclose(kappa[0, :, 0, 2], torch.ones(M))
    # UE 3 (2 layers) vs UE 0: max over UE 0's layer of the sum over UE 3's layers = 1.
    assert torch.allclose(kappa[0, :, 3, 0], torch.ones(M))
    assert torch.allclose(kappa[0, :, 4], torch.zeros(M, K))     # empty slot


def toy_inputs(c_n=1):
    valid = torch.zeros(c_n, K, dtype=torch.bool)
    valid[:, :4] = True
    avg = torch.tensor([[1., 2., 4., 1.] + [1.] * 6]).repeat(c_n, 1)
    rank = torch.tensor([[1, 2, 1, 1] + [0] * 6]).repeat(c_n, 1)
    rates = torch.full((c_n, K, M), 3.0)
    unsent = torch.full((c_n, K), float('inf'))
    static, sub = static_candidate_features(average=avg, rank=rank, unsent_bits=unsent, rates=rates,
                                            valid=valid, buffer_norm_bits=1000.)
    return dict(static=static, subband=sub, kappa=torch.zeros(c_n, M, K, K), valid=valid,
                candidate_ok=valid.clone(), edge_ok=torch.ones(c_n, K, M, dtype=torch.bool),
                reserved=torch.zeros(c_n, M, dtype=torch.bool), need_bits=unsent.clone(), average=avg)


def test_state_layout_and_blanking():
    x = toy_inputs()
    d = torch.zeros(1, K, dtype=torch.long)
    d[0, 1] = 9
    rho = torch.zeros(1, M, K)
    rho[0, 5, 2] = 0.7
    s = layer_state(x['static'], x['subband'], d, rho, x['valid'])
    assert s.shape == (1, STATE_SIZE)
    seg = s.reshape(K, 41)
    assert torch.allclose(seg[:, 0][:4], torch.tensor([.25, .5, 1., .25]))      # R_hat
    assert seg[1, 1] == 1.0 and seg[0, 1] == 0.5                                 # h_hat
    assert seg[1, 2] == 0.5                                                      # d_hat = 9 / 18
    assert seg[0, 3] == 1.0                                                      # b_hat (full buffer, clipped)
    assert seg[2, 5 + M + 5] == pytest.approx(0.7)                               # rho on RBG 5
    assert bool((seg[4:] == 0).all())                                            # blanked empty slots


def additive_score(gain):
    """Each member's bits = gain[ue] / number of members (crowding)."""
    g = torch.tensor(gain + [0.] * (K - len(gain)))

    def score(ues, cells, rbgs):
        n = (ues >= 0).sum(1, keepdim=True).clamp_min(1)
        return torch.where(ues >= 0, g[ues.clamp_min(0)] / n ** 0.5, torch.zeros(ues.shape))
    return score


def fixed_policy(choice):
    """Always choose `choice[layer]` where legal, else no allocation."""
    calls = {'n': 0}

    def policy(state, mask):
        layer = calls['n']
        calls['n'] += 1
        a = torch.full(mask.shape[:2], NO_ALLOCATION, dtype=torch.long)
        want = choice[layer]
        if want is not None:
            ok = mask[..., want]
            a[ok] = want
        return a, None
    return policy


def test_layer0_expert_is_buffer_aware_pf_and_indicator_sign():
    x = toy_inputs()
    # PF metric per RBG = gain / avg: UE0 10/1, UE1 12/2, UE2 30/4, UE3 5/1 -> UE0 best.
    x['need_bits'][0, 0] = 25.0           # UE0's data fits in 3 RBGs at 10 bits each
    out = one_lds_schedule(**x, score=additive_score([10., 12., 30., 5.]), policy=fixed_policy([2, None]),
                           layers=2)
    rec = out.layers[0]
    assert rec.expert_actions[0, :3].tolist() == [0, 0, 0]
    assert rec.expert_actions[0, 3] == 2                 # UE0 covered -> next best PF (UE2 7.5)
    assert bool((rec.indicator[0, :3] == -1).all())      # agent took UE2 where UE0 was better
    assert rec.indicator[0, 3] == 1
    assert bool(rec.decided.all())
    assert bool((out.members[0, :, 0] == 2).all())
    r = layer_rewards(rec, 0, torch.tensor([0.5]))
    assert r.item() == pytest.approx(0.5 * (15 - 3) / 18)


def test_masks_reserved_edges_eligibility_duplicates_and_buffer():
    x = toy_inputs()
    x['reserved'][0, 0] = True
    x['edge_ok'][0, 1, 1] = False
    x['candidate_ok'][0, 3] = False
    x['need_bits'][0, 2] = 15.0          # UE2 is covered after one RBG at layer 0 (bits 30 > 15)
    out = one_lds_schedule(**x, score=additive_score([10., 12., 30., 5.]), policy=fixed_policy([2, 2, 1]),
                           layers=3)
    m0, m1, m2 = (r.mask for r in out.layers)
    assert m0[0, 0].tolist() == [False] * K + [True]      # retransmission RBG: no new UE
    assert not m0[0, 1, 1] and m0[0, 2, 1]                # UE1 has no CSI on RBG 1
    assert not m0[0, :, 3].any()                          # UE3 may not get new data
    assert not out.layers[0].decided[0, 0]
    # UE2 got every free RBG at layer 0, so its buffer is covered: out for later layers, and never twice.
    assert not m1[0, :, 2].any()
    assert out.members[0, 0].tolist() == [-1, -1, -1]
    assert out.members[0, 5].tolist() == [2, 1, -1]       # packed from slot 0; layer 2 adds UE1
    assert out.members[0, 1].tolist() == [2, -1, -1]      # UE1 has no CSI on RBG 1


def test_expert_adds_a_second_ue_only_when_the_pf_sum_rises():
    x = toy_inputs()
    # Crowding by sqrt(n): adding UE j to {UE0} changes PF sum from 10 to (10 + g_j/avg_j)/sqrt(2).
    out = one_lds_schedule(**x, score=additive_score([10., 12., 30., 5.]), policy=fixed_policy([0, 3]),
                           layers=2)
    l1 = out.layers[1]
    assert bool((l1.expert_actions[0] == 2).all())        # (10 + 7.5)/1.41 = 12.4 > 10
    assert bool((l1.indicator[0] == -1).all())            # agent added UE3: (10 + 5)/1.41 = 10.6 < 12.4
    x2 = toy_inputs()
    out2 = one_lds_schedule(**x2, score=additive_score([10., 1., 1., 1.]), policy=fixed_policy([0, None]),
                            layers=2)
    assert bool((out2.layers[1].expert_actions[0] == NO_ALLOCATION).all())
    assert bool((out2.layers[1].indicator[0] == 1).all())


def test_masked_action_is_rejected():
    x = toy_inputs()
    x['candidate_ok'][0, 0] = False

    def bad(state, mask):
        return torch.zeros(mask.shape[:2], dtype=torch.long), None
    with pytest.raises(RuntimeError):
        one_lds_schedule(**x, score=additive_score([1.]), policy=bad, layers=1)


def test_follow_expert_executes_the_expert():
    x = toy_inputs()

    def never(state, mask):
        raise AssertionError('policy must not be called')
    out = one_lds_schedule(**x, score=additive_score([10., 12., 30., 5.]), policy=never, layers=2,
                           follow_expert=True)
    for rec in out.layers:
        assert torch.equal(rec.actions, rec.expert_actions)
        assert bool((rec.indicator == 1).all())


def test_pf_increment_reward():
    from oran_scheduler.schedulers.one_lds_temporal import pf_increment_reward
    gain = torch.zeros(1, 3, K + 1)
    mask = torch.zeros(1, 3, K + 1, dtype=torch.bool)
    mask[..., K] = True
    mask[0, 0, :2] = True
    gain[0, 0, :2] = torch.tensor([2.0, -1.0])     # RBG 0: best increment 2 (the TTI's largest)
    mask[0, 1, :2] = True
    gain[0, 1, :2] = torch.tensor([-0.5, -3.0])    # RBG 1: every UE lowers the PF sum
    decided = mask[..., :K].any(-1)                # RBG 2: nothing legal
    act = torch.tensor([[1, K, K]])
    r = pf_increment_reward(gain, mask, act, decided)
    assert r.tolist() == [[-0.5, 1.0, 0.0]]
    r = pf_increment_reward(gain, mask, torch.tensor([[0, 0, K]]), decided)
    assert r.tolist() == [[1.0, -0.25, 0.0]]
    r = pf_increment_reward(gain, mask, torch.tensor([[K, K, K]]), decided)
    assert r[0, 0] == -1.0                          # skipping a UE that would have helped


def test_two_lds_sequential_rbgs_and_state():
    from oran_scheduler.schedulers.two_lds_temporal import TWO_LDS_STATE_SIZE, two_lds_schedule
    x = toy_inputs()
    x['need_bits'][0, 2] = 50.0                    # UE2 covered after two RBGs (30 bits each)
    seen = []

    def take2(state, mask):
        seen.append((state.clone(), mask.clone()))
        a = torch.full((mask.shape[0],), K, dtype=torch.long)
        a[mask[:, 2]] = 2
        return a, None
    out = two_lds_schedule(**x, score=additive_score([10., 12., 30., 5.]), policy=take2, layers=2)
    assert out.state.shape == (1, 2, M, TWO_LDS_STATE_SIZE)
    assert out.members[0, :, 0].tolist() == [2, 2] + [-1] * 16      # buffer filter is exact inside a layer
    assert out.decided[0, 0].all()
    st, mk = seen[1]                                 # layer 0, RBG 1: UE2 already holds RBG 0
    seg = st[0, :80].reshape(K, 8)
    assert seg[2, 2] == pytest.approx(1 / 18)        # d_hat
    assert st[0, 80] == 0                            # nobody on RBG 1 yet
    st, mk = seen[M]                                 # layer 1, RBG 0: UE2 is on it
    assert st[0, 80] == pytest.approx(1 / 8)
    assert not mk[0, 2]
    assert out.gain[0, 0, 0, 2] == pytest.approx(30 / 4)            # PF gain of adding UE2 to an empty RBG
