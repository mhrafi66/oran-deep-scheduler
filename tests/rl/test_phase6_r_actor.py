"""Architecture R actor contracts, with explicitly synthetic causal-radio fixtures.

These are NOT generated Sionna results and certify no policy performance.
"""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4, K, M, STAGES
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors


def fullpool(*, available=17, valid=(0,2,5), eligible=(0,2,5), missing=()):
    ue=torch.zeros(40,16)
    packet=torch.zeros(40,4,14)
    packet_valid=torch.zeros(40,4,dtype=torch.bool)
    history=torch.zeros(40,8,6)
    history_valid=torch.zeros(40,8,dtype=torch.bool)
    edge=torch.zeros(40,18,8)
    edge_valid=torch.zeros(40,18,dtype=torch.bool)
    pair=torch.zeros(18,40,40,4)
    rbg=torch.zeros(18,6)
    rbg[:available,2]=1
    rbg[:,0]=1/16
    ue_valid=torch.zeros(40,dtype=torch.bool)
    elig=torch.zeros(40,dtype=torch.bool)
    for i,uid in enumerate(valid):
        ue_valid[uid]=True
        ue[uid,0]=.1+.05*i
        ue[uid,10]=.5 if i%2==0 else 1.
        ue[uid,12]=float(uid in missing)
        packet[uid,0,0]=.4+.01*i
        packet[uid,0,9]=1.
        packet_valid[uid,0]=True
        history[uid,0,0]=.2
        history_valid[uid,0]=True
        elig[uid]=uid in eligible
        if uid not in missing:
            edge[uid,:available,0]=.3+.1*i
            edge[uid,:available,5]=1
            edge_valid[uid,:available]=True
    for a in valid:
        for b in valid:
            if a!=b and a not in missing and b not in missing:
                pair[:available,a,b,0]=.4
                pair[:available,a,b,1]=.2
                pair[:available,a,b,2]=1.
    return Phase4CausalTensors(
        tti_index=2, ue=ue, packet=packet, packet_valid=packet_valid,
        history=history,history_valid=history_valid,edge=edge,
        edge_valid=edge_valid,pair=pair,rbg=rbg,
        global_features=torch.zeros(12),prefix=torch.zeros(18,10,5),
        ue_valid=ue_valid,eligible=elig,radio_complete=True,
        report_tti=1,radio_source_id='published:test-fixture-not-sionna')


def actor():
    torch.manual_seed(101)
    return RRelationalActor()


def test_gather_shapes_identity_and_zero_padded_rows():
    o=from_phase4(fullpool(),(0,2,5))
    o.validate()
    assert o.ue.shape==(10,16)
    assert o.packet.shape==(10,4,14)
    assert o.pair.shape==(18,10,10,4)
    assert o.candidate_ids==(0,2,5,-1,-1,-1,-1,-1,-1,-1)
    assert o.ranks[:3].tolist()==[1,2,1]
    assert not o.ue_valid[3:].any()
    assert not o.packet_valid[3:].any()
    assert not o.edge_valid[3:].any()
    assert not o.pair[:,3:].any()


def test_missing_radio_rejected_not_imputed_as_valid():
    t=replace(fullpool(),radio_complete=False)
    with pytest.raises(RuntimeError,match='Missing report-derived'):
        from_phase4(t,(0,))
    with pytest.raises(ValueError,match='Shortlist'):
        from_phase4(fullpool(),(0,0))
    with pytest.raises(ValueError,match='nonadmitted'):
        from_phase4(fullpool(),(10,))


def test_missing_edge_blocks_tx_but_a_previous_valid_report_is_legal():
    o=from_phase4(fullpool(missing=(2,)),(0,2,5))
    assert o.ranks[1].item()==1
    model=actor().eval()
    used=torch.zeros(18,10,dtype=torch.bool)
    stopped=torch.zeros(18,dtype=torch.bool)
    legal=model._legal(o,used,stopped)
    assert not legal[0,2]  # No executable channel for this candidate/RBG.
    assert legal[0,1] and o.report_tti < o.tti_index


def test_all_stop_and_unavailable_bands_are_absorbing():
    o=from_phase4(fullpool(available=0),(0,2,5))
    model=actor().eval()
    tr=model(o)
    assert torch.equal(tr.actions,torch.zeros(8,18,dtype=torch.long))
    assert torch.equal(tr.allocation.candidate_by_user_slot,torch.full((8,18),-1))
    assert tr.decision.queue_ue_by_candidate==(0,2,5)
    assert tr.logp.item()==pytest.approx(0.0,abs=1e-6)
    assert tr.stage_entropy.abs().max().item()==pytest.approx(0.0,abs=1e-6)
    assert tr.legal_masks[:,:,1:].sum().item()==0


def test_sampled_legal_groups_stop_and_exact_replay():
    o=from_phase4(fullpool(),(0,2,5))
    model=actor().eval()
    torch.manual_seed(8)
    tr=model(o)
    assert tr.actions.shape==(8,18)
    assert tr.legal_masks.shape==(8,18,11)
    assert tr.stage_logp.shape==(8,)
    assert tr.decision.allocation.candidate_by_user_slot.shape==(8,18)
    assert tr.actions[:,17].eq(0).all()
    for rbg in range(M):
        col=tr.actions[:,rbg].tolist()
        if 0 in col:
            first=col.index(0)
            assert all(x==0 for x in col[first:])
        selected=[x for x in col if x>0]
        assert len(selected)==len(set(selected))
        assert len(selected)<=8
        assert sum(o.ranks[x-1].item() for x in selected)<=16
    again=model.rollout(o,actions=tr.actions)
    assert torch.allclose(tr.logp,again.logp,atol=1e-5)
    assert torch.allclose(tr.stage_logp,again.stage_logp,atol=1e-5)
    assert torch.equal(tr.legal_masks,again.legal_masks)
    assert torch.allclose(tr.logp,tr.stage_logp.sum())
    wrong=tr.actions.clone()
    wrong[:,17]=1
    with pytest.raises(ValueError,match='Illegal'):
        model.rollout(o,actions=wrong)


def test_first_stop_forces_later_empty_in_replay():
    o=from_phase4(fullpool(),(0,2,5))
    forced=torch.zeros(8,18,dtype=torch.long)
    forced[0,0]=1
    forced[1,0]=2
    forced[2,0]=0
    tr=actor().rollout(o,actions=forced)
    assert tr.allocation.candidate_by_user_slot[:,0].tolist()==[0,1,-1,-1,-1,-1,-1,-1]
    illegal=forced.clone()
    illegal[4,0]=3
    with pytest.raises(ValueError,match='Illegal'):
        actor().rollout(o,actions=illegal)


def test_duplicate_selection_and_ineligible_masked():
    o=from_phase4(fullpool(eligible=(0,2)),(0,2,5))
    model=actor()
    legal=model._legal(o,torch.zeros(18,10,dtype=torch.bool),torch.zeros(18,dtype=torch.bool))
    assert not bool(legal[0,3])
    action=torch.zeros(8,18,dtype=torch.long)
    action[0,0]=1
    action[1,0]=1
    with pytest.raises(ValueError,match='Illegal'):
        model.rollout(o,actions=action)


def test_candidate_permutation_equivariance_trace_likelihood():
    t=fullpool()
    a=from_phase4(t,(0,2,5))
    b=from_phase4(t,(5,0,2))
    model=actor().eval()
    actions=torch.zeros(8,18,dtype=torch.long)
    actions[0,0]=1  # physical UE 0
    actions[1,0]=2  # physical UE 2
    actions[0,1]=3  # physical UE 5
    converted=actions.clone()
    code={0:0,1:2,2:3,3:1}
    for old,new in code.items():
        converted[actions==old]=new
    with torch.no_grad():
        score_a=model.rollout(a,actions=actions)
        score_b=model.rollout(b,actions=converted)
    assert torch.allclose(score_a.logp,score_b.logp,atol=2e-4,rtol=2e-5)
    assert torch.allclose(score_a.stage_logp,score_b.stage_logp,atol=2e-4,rtol=2e-5)


def test_actor_backprop_and_one_physical_tti_only():
    o=from_phase4(fullpool(),(0,2,5))
    before=[x.clone() for x in (o.ue,o.edge,o.pair,o.rbg)]
    model=actor().train()
    actions=torch.zeros(8,18,dtype=torch.long)
    actions[0,0]=1
    actions[0,1]=2
    t=model.rollout(o,actions=actions)
    objective= -t.logp - 0.001*t.stage_entropy.sum()
    objective.backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.abs().sum().item() for g in gradients)>0
    assert o.tti_index==2
    assert all(torch.equal(now,prev) for now,prev in zip((o.ue,o.edge,o.pair,o.rbg),before))


def test_invalid_rank_and_report_future_rejected():
    o=from_phase4(fullpool(),(0,2,5))
    bad=o.ranks.clone()
    bad[0]=3
    with pytest.raises(ValueError,match='ranks'):
        replace(o,ranks=bad).validate()
    with pytest.raises(ValueError,match='Future'):
        replace(o,report_tti=o.tti_index+1).validate()

@pytest.mark.parametrize('seed',range(15))
def test_randomized_prefix_legality_and_replay(seed):
    # Independent seeded action traces with mixture of rank 1/2 and empty bands.
    n=1+(seed%10)
    t=fullpool(available=seed%19,valid=tuple(range(n)),eligible=tuple(i for i in range(n) if (i+seed)%3 != 0))
    obs=from_phase4(t,tuple(range(n)))
    model=actor().eval()
    gen=torch.Generator(device='cpu').manual_seed(seed+401)
    trace=model(obs,generator=gen)
    assert torch.isfinite(trace.logp)
    assert trace.legal_masks.gather(2,trace.actions.unsqueeze(-1)).all()
    for m in range(M):
        chosen=[x-1 for x in trace.actions[:,m].tolist() if x>0]
        assert len(chosen)==len(set(chosen))
        assert sum(int(obs.ranks[x]) for x in chosen) <= 16
        if m >= seed%19:
            assert not chosen
    with torch.no_grad():
        replay=model.rollout(obs,actions=trace.actions)
    assert torch.allclose(trace.logp,replay.logp,atol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_rank_stream_sum_and_full_actor_on_device(device):
    """Regression: CUDA does not implement Long tensor matvec (addmv_impl_cuda).

    Run BOTH the actor legality mask and the decoder's prefix computation,
    then replay/backpropagate on the requested device.
    """
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("Requires an allocated CUDA GPU")
    obs=from_phase4(fullpool(),(0,2,5)).to(device)
    model=actor().to(device).train()
    used=torch.zeros(18,10,dtype=torch.bool,device=device)
    used[0,0]=True  # rank 1
    used[0,1]=True  # rank 2
    used[1,1]=True  # rank 2
    stopped=torch.zeros(18,dtype=torch.bool,device=device)
    expected=[3,2,0]
    observed=((used.to(obs.ranks.dtype) * obs.ranks.unsqueeze(0)).sum(-1))
    assert observed[:3].tolist()==expected
    legal=model._legal(obs,used,stopped)
    assert legal.shape==(18,11)
    assert not bool(legal[0,1]) and not bool(legal[0,2])
    cache=model.encoder(obs)
    logits=model.decoder(obs,cache,used,stage=2)
    assert logits.shape==(18,11)
    assert bool(torch.isfinite(logits).all())
    trace=model(obs,greedy=True)
    replay=model.rollout(obs,actions=trace.actions)
    assert torch.allclose(trace.logp,replay.logp,rtol=1e-5,atol=1e-5)
    loss=-trace.logp / 18 - 0.001 * trace.stage_entropy.mean()
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
    assert sum(float(g.abs().sum()) for g in grads)>0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_from_phase4_gathers_full_pool_on_target_device(device):
    """Full-pool CUDA gather must preserve tensor device throughout."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("Requires allocated CUDA GPU")

    raw = fullpool()
    fields = (
        "ue", "packet", "packet_valid", "history",
        "history_valid", "edge", "edge_valid", "pair",
        "rbg", "global_features", "prefix",
        "ue_valid", "eligible",
    )

    full = replace(
        raw,
        **{name: getattr(raw, name).to(device) for name in fields}
    )

    observation = from_phase4(full, (0, 2, 5))
    observation.validate()

    assert observation.ue.device == torch.device(device)
    assert observation.ranks.device == torch.device(device)
    assert observation.ue_valid.device == torch.device(device)
    assert observation.pair.device == torch.device(device)
    assert observation.candidate_ids[:3] == (0, 2, 5)
    assert observation.ranks[:3].tolist() == [1, 2, 1]

    model = actor().to(device)
    trace = model(observation, greedy=True)

    assert trace.actions.device == torch.device(device)
    assert trace.legal_masks.device == torch.device(device)
