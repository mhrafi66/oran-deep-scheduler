from types import SimpleNamespace as Obj
import pytest
import torch
from oran_scheduler.rl.phase6_r_reported_pf import PublicACKPFHistory, reported_su_pf_allocation


def pub(t, flows=(), events=(), harq=()):
    return Obj(tti_index=t, flows=flows, new_public_events=events, harq=harq)


def flow(u, *pids):
    return Obj(ue_index=u, packets=[Obj(packet_id=p) for p in pids])


def event(pid, size):
    return Obj(kind='confirmed_range', packet_id=pid, start=0, end=size)


def decision(public, history, scores=None, retry=()):
    if scores is None:
        scores = torch.ones((2,18))
    return reported_su_pf_allocation(public=public,
        eligible=torch.tensor([True,True]),reported_scores=scores,
        retry_reservations=retry,history=history)


def test_report_only_allocation_is_bounded_and_responds_to_scores():
    h=PublicACKPFHistory()
    p=pub(0,[flow(0,1),flow(1,2)])
    h.accept(p)
    score=torch.stack((torch.tensor([2.]*9+[.1]*9),torch.tensor([.1]*9+[2.]*9)))
    a=decision(p,h,score)
    assert a.shape==(8,18)
    assert a[0,:9].tolist()==[0]*9
    assert a[0,9:].tolist()==[1]*9
    assert (a[1:]==-1).all()


def test_public_ack_history_not_early_and_no_double_count():
    h=PublicACKPFHistory()
    h.accept(pub(0,[flow(0,1)]))
    before=h.averages[:]
    h.accept(pub(1,[flow(0,1)], [event(1,100)]))
    assert h.averages[0]>before[0]
    with pytest.raises(ValueError): h.accept(pub(1))
    with pytest.raises(ValueError): h.accept(pub(3))


def test_pending_ue_not_retransmitted_as_new():
    h=PublicACKPFHistory()
    p=pub(0,[flow(0,1),flow(1,2)],harq=[Obj(ue_index=0)])
    h.accept(p)
    a=decision(p,h)
    assert (a[0]==1).sum()==9
    assert not (a==0).any()


def test_forced_retries_preserved_and_no_overlapping_new_data():
    h=PublicACKPFHistory()
    p=pub(0,[flow(0,1),flow(1,2)],harq=[Obj(ue_index=0)])
    h.accept(p)
    retry=Obj(ue_index=0,rbgs=(3,4,5))
    a=decision(p,h,retry=(retry,))
    assert [int(a[0,r]) for r in (3,4,5)] == [0,0,0]
    assert all((a[:,r]==1).sum()==0 for r in (3,4,5))


def test_pf_responds_to_public_credit():
    h=PublicACKPFHistory()
    h.accept(pub(0,[flow(0,11),flow(1,12)]))
    h.accept(pub(1,[flow(0,11),flow(1,12)],[event(11,100)]))
    a=decision(pub(1,[flow(0,11),flow(1,12)]),h)
    assert (a[0]==1).sum()==9
    assert h.averages[0] > h.averages[1]


def test_invalid_inputs_rejected():
    h=PublicACKPFHistory()
    p=pub(0)
    h.accept(p)
    with pytest.raises(ValueError): decision(p,h,torch.ones(2,17))
    with pytest.raises(ValueError): decision(p,h,torch.ones(2,18)*float('nan'))
    with pytest.raises(ValueError): decision(p,h,retry=(Obj(ue_index=0,rbgs=(1,1)),))
