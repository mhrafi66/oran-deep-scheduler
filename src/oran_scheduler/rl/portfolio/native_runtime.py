"""Sequential native training and generation checkpoints. Every accepted generation is atomic."""
from dataclasses import asdict
from pathlib import Path
import os
import tempfile
import torch

from .native_window import WorldStream
from .native_fit import update_window
from .s_training import WorldReplayEntry,allocation_from_traces,with_retries
from .network_models import capture_public_frame
from .temporal_collection import TemporalWorld,collect_temporal
from .physical_returns import completed_cohort_targets
from .w_service_duals import WServiceDualController
from .checkpoint_v2 import pack,unpack,runtime_contract
from .campaign_contract import atomic_json
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.simulator.temporal_snapshot import boundary,rewind,pack as pack_world,unpack as unpack_world
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.utils.physical_rng import capture_rng,restore_rng
from oran_scheduler.utils.event_rng import event_seed
from oran_scheduler.utils.repro_trace import digest


class NativeRuntime:
    def __init__(self,learner,source,*,calibration_sha=None,window=2048,labels=128):
        self.learner=learner
        self.arch=learner.architecture
        self.config=learner.config
        self.p=TemporalProtocol(**self.config['temporal'])
        self.device=str(next(learner.actor.parameters()).device)
        self.window,self.labels=window,labels
        if not 1<=window<=2048 or not 1<=labels<=min(window,128):raise ValueError('Invalid native budget')
        if self.config['mode']=='full-scale' and (window,labels)!=(2048,128):
            raise ValueError('Production collection dimensions are frozen')
        if self.arch=='P' and not calibration_sha:raise ValueError('Missing held-out calibration digest')
        self.contract=dict(source=source,config=self.config,device=self.device,runtime=runtime_contract(),
                           schema=1,calibration=calibration_sha,window=window,labels=labels)
        self.duals=WServiceDualController()
        self.next_dual=16384
        self.stream=WorldStream(self.make_world,self.arch)

    def make_world(self,episode):
        # Cell/UE identities and price layout are stable across a dual block.
        seed=event_seed(self.config['seed'],'native-live',episode)%(2**31-1)
        return TemporalWorld(self.p,layout_seed=self.config['seed'],cohort_seed=seed,
            channel_seed=event_seed(seed,"independent-fading")%(2**31-1),
            prices=self.duals.snapshot(),version=self.duals.version,device=self.device)

    def s_step(self):
        self.stream.ensure_world()
        w=self.stream.world
        actor=self.learner.actor
        prices=self.duals.snapshot()
        with torch.no_grad():
            frame=capture_public_frame(w.net.states)
            tr,_,records=w.policy_step('S',actor,greedy=False)
            short={c:tuple(u for u in r.observation.candidate_ids if u>=0) for c,r in records.items()}
            fixed=tuple((c,u,b) for c,r in records.items() for u,b in r.reserved_incidence)
            next_frame=None if tr.terminated else capture_public_frame(w.net.states)
            following={}
            next_reserved=[]
            if not tr.terminated:
                for c in range(self.p.active_cells):
                    state,_,ranking=w.policy_inputs(c)
                    following[c]=tuple(shortlist_with_required_retries(state,ranking))
                    next_reserved.extend((c,r.ue_index,tuple(r.rbgs)) for r in state.retry_reservations)
            entry=WorldReplayEntry(frame,next_frame,short,following,with_retries(allocation_from_traces(
                {c:r.native_trace for c,r in records.items()},'cpu'),fixed),
                torch.tensor([tr.cells[c].reward_and_costs for c in range(21)],dtype=torch.float64),
                tr.terminated,self.learner.s_clock.updates,fixed,tuple(next_reserved))
        steps=self.learner.s_clock.append(entry,self.learner.replay,self.learner.mpo,prices,self.learner.replay_generator)
        self.learner.world_ttis+=1
        if tr.terminated:
            self.stream.world=None
            self.stream.episode+=1
        return steps

    def iteration(self):
        self.learner.prepare_collection()
        self.stream.ensure_world()
        w=self.stream.world
        remaining=self.p.total-w.net._clock
        until=self.next_dual-self.learner.world_ttis
        # Defer price changes to the first real cohort closure at/after C6.
        to_boundary=remaining
        if until>remaining:
            to_boundary+=((until-remaining+self.p.total-1)//self.p.total)*self.p.total
        n=self.window if self.arch=="P" else min(self.window,to_boundary)
        if self.arch=='S':
            steps=[]
            for _ in range(n):steps.extend(self.s_step())
            self.learner.version+=1
            result=dict(mpo_updates=self.learner.s_clock.updates,world_ttis=self.learner.world_ttis,steps=steps)
        else:
            labels=min(self.labels,n)
            w=self.stream.collect(self.learner.actor,steps=n,label_count=labels)
            result=update_window(self.learner,w,self.duals.snapshot(),self.duals.version)
        if self.arch=='P' and self.learner.world_ttis>=self.next_dual and self.stream.world is not None:
            # Preserve exactly 128 labels per 2048 fitted interactions. Finish the
            # open cohort under frozen prices before C6 and account for this
            # additional collection separately from fitted on-policy samples.
            with torch.no_grad():
                tail_world=self.stream.world
                tail_ttis=tail_world.p.total-tail_world.net._clock
                for _ in range(tail_ttis):
                    tr,_,_=tail_world.policy_step('P',self.learner.actor,greedy=False,record=False)
                if not tr.terminated:raise ValueError('P dual block did not close')
            self.learner.world_ttis+=tail_ttis
            result['dual_closure_extra_world_ttis']=tail_ttis
            self.stream.episode+=1
            self.stream.world=self.stream.tape=None
        if self.learner.world_ttis>=self.next_dual and self.stream.world is None:
            result['service_update']=self.advance_duals()
        return result

    def advance_duals(self):
        import copy
        frozen=copy.deepcopy(self.learner.actor).eval().requires_grad_(False)
        targets,ids=[],[]
        for i in range(4):
            seed=event_seed(self.config['seed'],'native-dual-eval',self.duals.version,i)%(2**31-1)
            _,traj=collect_temporal(self.arch,frozen,self.p,layout_seed=self.config['seed'],cohort_seed=seed,
                channel_seed=event_seed(seed,"dual-fading")%(2**31-1),prices=self.duals.snapshot(),version=self.duals.version,device=self.device)
            targets.append(completed_cohort_targets(traj,self.duals.snapshot()))
            ids.append(f'block-{self.duals.version}-seed-{seed}')
        report=asdict(self.duals.update_from_completed_evaluations(targets,ids))
        if self.arch=='S':
            self.learner.mpo.on_dual_change(self.duals.version)
            q_steps=0
            while self.learner.mpo.refresh_remaining:
                entries=self.learner.replay.sample(32,self.learner.replay_generator)
                self.learner.mpo.update(entries,self.duals.snapshot(),policy_improvement=False)
                q_steps+=1
            report['q_only_refresh']=q_steps
        if self.arch=='P':
            self.learner.p_labels.clear()
            self.learner.label_version=self.duals.version
        self.next_dual=self.learner.world_ttis+16384
        return report

    def save(self,path):
        from .p_scenario import PublicTape
        data=dict(contract=self.contract,learner=pack(self.learner.state_dict()),duals=pack(self.duals.state_dict()),
            next_dual=self.next_dual,episode=self.stream.episode,rng=capture_rng(),world=None,tape=None)
        if self.stream.world is not None:
            data['world']=pack_world(boundary(self.stream.world))
            if self.stream.tape is not None:data['tape']=pack_world(vars(self.stream.tape))
        path=Path(path)
        if path.exists():raise FileExistsError(path)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            try:
                torch.save(data,f)
                f.flush()
                os.fsync(f.fileno())
                os.replace(tmp,path)
            finally:tmp.unlink(missing_ok=True)

    def load(self,path):
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['contract']!=self.contract:raise ValueError('Native checkpoint provenance mismatch')
        self.learner.load_state_dict(unpack(data['learner']))
        self.duals.load_state_dict(unpack(data['duals']))
        self.stream.episode=data['episode']
        self.next_dual=data['next_dual']
        self.stream.world=self.stream.tape=None
        if data['world'] is not None:
            self.stream.ensure_world()
            rewind(self.stream.world,unpack_world(data['world']))
            if self.arch=='P':vars(self.stream.tape).update(unpack_world(data['tape']))
        restore_rng(data['rng'])
