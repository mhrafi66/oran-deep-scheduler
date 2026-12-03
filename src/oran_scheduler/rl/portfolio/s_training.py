"""Whole-world replay, twin Bellman learning and native sampled MPO for S.

No PPO/SAC substitution. Replay stores raw component feedback and complete
incidence; current multipliers rebuild both actor and Q inputs. A dual change
requires Q-only refresh before further policy improvement.
"""
from dataclasses import dataclass
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from oran_scheduler.rl.phase6_r_actor import from_phase4
from .network_models import JointAllocationQ,relabel_frame
from .learning_core import exact_masked_categorical_kl,s_polyak_update
from .s_mpo import mpo_eta_loss


@dataclass(frozen=True)
class WorldReplayEntry:
    frame: object
    next_frame: object | None
    shortlists: dict
    next_shortlists: dict
    allocation: torch.Tensor
    feedback: torch.Tensor
    terminal: bool
    behavior_version: int
    reserved: tuple = ()
    next_reserved: tuple = ()


class WorldReplay:
    def __init__(self,capacity=8192):
        if type(capacity) is not int or capacity<1: raise ValueError('Replay capacity')
        self.capacity=capacity;self.entries=[];self.cursor=0

    def append(self,entry):
        if entry.allocation.shape!=(21,18,40) or entry.feedback.shape!=(21,44):
            raise ValueError('Only complete world transitions may enter replay')
        if entry.terminal != (entry.next_frame is None):
            raise ValueError('Missing next state must mean real terminal')
        if len(self.entries)<self.capacity:self.entries.append(entry)
        else:self.entries[self.cursor]=entry
        self.cursor=(self.cursor+1)%self.capacity

    def sample(self,size,generator):
        if not self.entries or size<1:raise ValueError('Empty replay/sample')
        return [self.entries[i] for i in torch.randint(len(self.entries),(size,),generator=generator).tolist()]

    def state_dict(self):
        return dict(capacity=self.capacity,cursor=self.cursor,entries=self.entries)

    def load_state_dict(self,state):
        if state['capacity']!=self.capacity:raise ValueError('Replay capacity changed')
        self.entries=list(state['entries']);self.cursor=state['cursor']
        if len(self.entries)>self.capacity or not 0<=self.cursor<self.capacity:
            raise ValueError('Invalid replay checkpoint')


def allocation_from_traces(traces,device):
    incidence=torch.zeros(21,18,40,dtype=torch.bool,device=device)
    for cid,trace in traces.items():
        ids=trace.decision.queue_ue_by_candidate
        for m in range(18):
            for pos in trace.allocation.candidate_by_user_slot[:,m].tolist():
                if pos>=0: incidence[cid,m,ids[pos]]=True
    return incidence


def with_retries(incidence, reservations):
    for c,u,bands in reservations:
        incidence[c,list(bands),u] = True
    return incidence


def cohort_replay_entries(trajectory,frames,version):
    if trajectory.architecture!='S' or not trajectory.terminal or len(frames)!=len(trajectory.records):
        raise ValueError('S closed physical cohort required')
    for t,record in enumerate(trajectory.records):
        short=lambda row:{c:tuple(u for u in s.observation.candidate_ids if u>=0)
                          for c,s in row.actors.items()}
        def reserved(row):
            return tuple((c,u,bands) for c,s in row.actors.items() for u,bands in s.reserved_incidence)
        fixed = reserved(record)
        traces={c:s.native_trace for c,s in record.actors.items()}
        yield WorldReplayEntry(frames[t],None if record.terminated else frames[t+1],
            short(record),{} if record.terminated else short(trajectory.records[t+1]),
            with_retries(allocation_from_traces(traces,'cpu'),fixed),record.feedback.clone(),record.terminated,version,
            fixed,() if record.terminated else reserved(trajectory.records[t+1]))


def add_cohort_to_replay(replay,trajectory,frames,version):
    for entry in cohort_replay_entries(trajectory,frames,version):
        replay.append(entry)


def sample_world(actor,frame,shortlists,duals,*,generator=None):
    frame=relabel_frame(frame,duals)
    return {cid:actor(from_phase4(frame.cells[cid],ids),generator=generator)
            for cid,ids in sorted(shortlists.items())}


def replay_world(actor,frame,shortlists,duals,traces):
    frame=relabel_frame(frame,duals)
    return {cid:actor(from_phase4(frame.cells[cid],shortlists[cid]),actions=traces[cid].actions)
            for cid in sorted(traces)}


def world_logp(traces,device):
    return torch.stack([x.logp for x in traces.values()]).sum() if traces else torch.zeros((),device=device)


def world_reference_kl(old,new):
    values=[]
    for cid,trace in old.items():
        live=new[cid]
        if not torch.equal(trace.legal_masks,live.legal_masks):raise ValueError('MPO support drift')
        values.append(exact_masked_categorical_kl(trace.categorical_logits,
                      live.categorical_logits,trace.legal_masks).sum())
    if not values:raise ValueError('No policy atoms in reference KL sample')
    return torch.stack(values).sum()


class SampledMPOTrainer:
    def __init__(self,actor,*,actor_lr=1e-4,q_lr=2e-4,candidates=32,next_samples=4):
        if candidates<2 or next_samples!=4:raise ValueError('MPO requires >=2 candidates and four next actions')
        self.actor=actor;self.candidates=candidates;self.next_samples=next_samples
        device=next(actor.parameters()).device
        self.twins=nn.ModuleList([JointAllocationQ(),JointAllocationQ()]).to(device)
        self.targets=copy.deepcopy(self.twins).requires_grad_(False).eval()
        self.actor_optimizer=torch.optim.Adam(actor.parameters(),lr=actor_lr)
        self.q_optimizer=torch.optim.Adam(self.twins.parameters(),lr=q_lr)
        self.raw_eta=nn.Parameter(torch.tensor(math.log(math.expm1(1.)),device=device))
        self.eta_optimizer=torch.optim.Adam([self.raw_eta],lr=.01)
        self.alpha=1.;self.dual_version=0;self.refresh_remaining=0

    def on_dual_change(self,version):
        if version!=self.dual_version+1:raise ValueError('Nonsequential dual version')
        self.dual_version=version;self.refresh_remaining=256

    def update(self,entries,duals,*,policy_improvement=True):
        device=next(self.actor.parameters()).device
        lam=duals.to(device)
        q_before=copy.deepcopy(self.twins.state_dict())
        self.q_optimizer.zero_grad(set_to_none=True)
        qloss=0.
        for e in entries:
            frame=e.frame.to(device);fb=e.feedback.to(device)
            with torch.no_grad():
                scalar=(fb[:,0]-(fb[:,1:]*lam).sum(-1)).mean()
                nxt=[]
                if not e.terminal:
                    next_frame=e.next_frame.to(device)
                    for _ in range(4):
                        traces=sample_world(self.actor,next_frame,e.next_shortlists,lam)
                        alloc=with_retries(allocation_from_traces(traces,device),e.next_reserved)
                        nxt.append(torch.stack([q(next_frame,alloc,lam) for q in self.targets]).min())
                target=scalar+(torch.stack(nxt).mean() if nxt else 0.)
            qs=[q(frame,e.allocation.to(device),lam) for q in self.twins]
            loss=sum((q-target).square() for q in qs)/(2*len(entries))
            if not torch.isfinite(loss):raise ValueError('Nonfinite Bellman loss')
            loss.backward();qloss+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(self.twins.parameters(),1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite Q gradient')
        self.q_optimizer.step()
        q_changed=sum(not torch.equal(q_before[k],v) for k,v in self.twins.state_dict().items())
        for target,q in zip(self.targets,self.twins):s_polyak_update(target,q,.005)
        if self.refresh_remaining:
            self.refresh_remaining-=1
            return dict(q_loss=qloss,q_parameter_tensors_changed=q_changed,q_only_refresh_remaining=self.refresh_remaining)
        if not policy_improvement:return dict(q_loss=qloss,q_parameter_tensors_changed=q_changed)
        reference=copy.deepcopy(self.actor).eval().requires_grad_(False)
        improvement=[]
        genuine_policy_atoms=0
        with torch.no_grad():
            for e in entries:
                if not e.shortlists:continue
                frame=e.frame.to(device);samples=[];qvalues=[]
                for _ in range(self.candidates):
                    traces=sample_world(reference,frame,e.shortlists,lam)
                    genuine_policy_atoms += sum(int((t.legal_masks.sum(-1)>1).sum()) for t in traces.values())
                    samples.append(traces)
                    a=with_retries(allocation_from_traces(traces,device),e.reserved)
                    qvalues.append(torch.stack([q(frame,a,lam) for q in self.twins]).min())
                # Separate unweighted reference prefixes; never elite samples.
                independent=sample_world(reference,frame,e.shortlists,lam)
                improvement.append((frame,e.shortlists,samples,torch.stack(qvalues),independent))
        if genuine_policy_atoms == 0:
            # A singleton law has log-probability and KL identically zero.
            # Adam can nevertheless move parameters using teacher momentum.
            return dict(q_loss=qloss, q_parameter_tensors_changed=q_changed,
                        genuine_policy_atoms=0, actor_skipped='no stochastic policy choices')
        qvalues=torch.stack([row[3] for row in improvement]).detach()
        for _ in range(10):
            self.eta_optimizer.zero_grad(set_to_none=True)
            eta=F.softplus(self.raw_eta)+1e-4
            eta_loss=mpo_eta_loss(qvalues,eta,.1)
            eta_loss.backward();self.eta_optimizer.step()
        weights=(qvalues/(F.softplus(self.raw_eta).detach()+1e-4)).softmax(-1).detach()
        reports=[]
        for epoch in range(2):
            before=copy.deepcopy(self.actor.state_dict());opt=copy.deepcopy(self.actor_optimizer.state_dict())
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss_value=0.
            for i,(frame,shortlists,samples,_,independent) in enumerate(improvement):
                for n,traces in enumerate(samples):
                    live=replay_world(self.actor,frame,shortlists,lam,traces)
                    loss=-weights[i,n]*world_logp(live,device)/len(improvement)
                    loss.backward();loss_value+=float(loss.detach())
                new=replay_world(self.actor,frame,shortlists,lam,independent)
                (self.alpha*world_reference_kl(independent,new)/len(improvement)).backward()
            grad=torch.nn.utils.clip_grad_norm_(self.actor.parameters(),1.)
            if not torch.isfinite(grad):raise ValueError('Nonfinite MPO policy gradient')
            if float(grad) == 0.:
                reports.append(dict(epoch=epoch,accepted=False,gradient_norm=0.,policy_loss=loss_value,
                                    changed_parameter_tensors=0,reason='zero policy gradient'))
                break
            self.actor_optimizer.step()
            try:
                with torch.no_grad():
                    if any(not bool(torch.isfinite(p).all()) for p in self.actor.parameters()):
                        raise FloatingPointError('Nonfinite MPO updated policy')
                    kl=torch.stack([world_reference_kl(row[4],replay_world(self.actor,row[0],row[1],lam,row[4]))
                                    for row in improvement]).mean().item()
            except Exception:
                self.actor.load_state_dict(before);self.actor_optimizer.load_state_dict(opt)
                raise
            accepted=math.isfinite(kl) and kl<=2*.02*21
            if not accepted:self.actor.load_state_dict(before);self.actor_optimizer.load_state_dict(opt)
            self.alpha=max(0.,self.alpha+.01*(kl-.02*21)) if math.isfinite(kl) else self.alpha
            changed=sum(not torch.equal(before[k],v) for k,v in self.actor.state_dict().items())
            reports.append(dict(epoch=epoch,accepted=accepted,gradient_norm=float(grad),policy_loss=loss_value,world_kl=kl,changed_parameter_tensors=changed))
            if not accepted:break
        return dict(q_loss=qloss,q_parameter_tensors_changed=q_changed,genuine_policy_atoms=genuine_policy_atoms,candidate_q_spread=(qvalues.amax(-1)-qvalues.amin(-1)).tolist(),
                    effective_candidates=weights.square().sum(-1).reciprocal().tolist(),actor=reports,eta=float(F.softplus(self.raw_eta).detach()+1e-4),alpha=self.alpha)

    def state_dict(self):
        return dict(twins=self.twins.state_dict(),targets=self.targets.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),q_optimizer=self.q_optimizer.state_dict(),
            raw_eta=self.raw_eta.detach(),eta_optimizer=self.eta_optimizer.state_dict(),
            alpha=self.alpha,dual_version=self.dual_version,refresh_remaining=self.refresh_remaining)

    def load_state_dict(self,state):
        self.twins.load_state_dict(state['twins']);self.targets.load_state_dict(state['targets'])
        for name in ('actor_optimizer','q_optimizer','eta_optimizer'):
            getattr(self,name).load_state_dict(state[name])
        with torch.no_grad():self.raw_eta.copy_(state['raw_eta'])
        self.alpha=state['alpha'];self.dual_version=state['dual_version'];self.refresh_remaining=state['refresh_remaining']
