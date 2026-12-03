"""Fixed-policy world windows with real episode terminals and next-boundary bootstrap."""
from dataclasses import dataclass
import torch
from .network_models import ConstructionPrefix,capture_public_frame
from .p_budget import label_root_indices
from .p_scenario import PublicTape
from .physical_trajectory import PortfolioPhysicalTTIRecord
from .prefix_training import initial_prefix,x_position
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries


def next_prefix(world,arch):
    prefix=ConstructionPrefix.empty()
    if arch!='T':
        for c in range(world.p.active_cells):
            state,_,rank=world.policy_inputs(c)
            ids=shortlist_with_required_retries(state,rank)
            prefix.selected[c,list(ids)]=True
    if arch=='X' and world.p.active_cells:
        prefix.position[0]=x_position(0)
    return prefix


@dataclass
class NativeWindow:
    records:list
    frames:list
    labels:list
    next_frame:object
    next_prefix:object


class WorldStream:
    """Keep the physical ledger alive across optimizer windows. Reset only at a true terminal."""
    def __init__(self,factory,arch,*,frame=capture_public_frame):
        self.factory=factory
        self.arch=arch
        self.frame=frame
        self.episode=0
        self.world=None
        self.tape=None

    def ensure_world(self):
        if self.world is None:
            self.world=self.factory(self.episode)
            if self.arch=='P':
                self.tape=PublicTape(self.world.p.arrivals(self.world.seed,0))
                self.tape.capture_start(self.world)

    @torch.no_grad()
    def collect(self,actor,*,steps=2048,label_count=128,stop_at_closure=False):
        schedule=label_root_indices(actual_ttis=steps,labels=label_count,min_root=min(2,steps-label_count)) if self.arch=='P' else ()
        records,frames,labels=[],[],[]
        for offset in range(steps):
            self.ensure_world()
            w=self.world
            t=w.net._clock
            if offset in schedule:
                labels.append((offset,w.seed,self.tape.at_root()))
            frames.append(self.frame(w.net.states))
            tr,_,snap=w.policy_step(self.arch,actor,greedy=False,record=self.arch!='P',
                                    recorder=self.tape if t+1<w.p.total else None)
            rows=torch.tensor([tr.cells[c].reward_and_costs for c in range(21)],dtype=torch.float64)
            if tr.physical_tti!=t or tr.terminated!=(t+1==w.p.total):
                raise ValueError('Physical boundary mismatch')
            records.append(PortfolioPhysicalTTIRecord(t,rows,snap,tr.terminated))
            if tr.terminated:
                self.world=self.tape=None
                self.episode+=1
                if stop_at_closure:break
        last=None if self.world is None else self.frame(self.world.net.states)
        prefix=next_prefix(self.world,self.arch) if last is not None and self.arch in ('R','X','T') else None
        return NativeWindow(records,frames,labels,last,prefix)


def window_gae(feedback,values,terminal,following,decay=.95):
    if feedback.shape!=values.shape or values.shape[1:]!=(21,44) or following.shape!=(21,44):
        raise ValueError('Expected complete 21-cell, 44-component boundary values')
    if len(terminal)!=len(values) or not 0<=decay<=1:
        raise ValueError('Invalid physical clock')
    if terminal[-1] and following.count_nonzero():raise ValueError('Nonzero terminal bootstrap')
    if not all(torch.isfinite(v).all() for v in (feedback,values,following)):
        raise ValueError('Nonfinite physical target')
    gae=torch.empty_like(values)
    carry=torch.zeros_like(following)
    for i in reversed(range(len(values))):
        if terminal[i]:
            carry=feedback[i]-values[i]
        else:
            vnext=values[i+1] if i+1<len(values) else following
            carry=feedback[i]+vnext-values[i]+decay*carry
        gae[i]=carry
    return gae+values


@torch.no_grad()
def frozen_targets(window,critic,arch,decay):
    device=next(critic.parameters()).device
    def value(frame,prefix=None):
        args=(prefix.to(device),) if prefix is not None else ()
        return critic(frame.to(device),*args).cpu().double()
    v=torch.stack([value(f,initial_prefix(r) if arch in ('R','X','T') else None)
                   for f,r in zip(window.frames,window.records)])
    last=value(window.next_frame,window.next_prefix) if window.next_frame is not None else torch.zeros_like(v[0])
    return v,window_gae(torch.stack([r.feedback for r in window.records]),v,
                        [r.terminated for r in window.records],last,decay)
