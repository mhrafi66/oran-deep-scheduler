"""One independent native learner per process; reduced physical acceptance only."""
import copy
import torch
from .network_models import FullPoolNetworkValue,initialize_phase4
from .x_integrated_value import XPhysicalPrefixValue
from .prefix_training import freeze_prefix_batch,prefix_ppo_epochs,fit_prefix_values
import os as _os
if _os.environ.get('ORAN_RT_CRITIC_IMPL', 'reference') != 'reference':
    # Opt-in fast prefix-critic workloads (critic_fast.py; shared with R/T); default keeps the original functions.
    from .critic_fast import select as _select_critic
    freeze_prefix_batch, fit_prefix_values = _select_critic(_os.environ['ORAN_RT_CRITIC_IMPL'])
from .physical_returns import completed_cohort_targets,physical_boundary_gae
from .w_physical_vmpo import make_w_physical_actor_batch
from .w_adaptive_vmpo import WAdaptiveVMPOPrices,w_adaptive_vmpo_step
from .s_training import WorldReplay,SampledMPOTrainer,add_cohort_to_replay
from .x_evidence_gate import XUpdateGate,surrogate_gradient,sign_flip_agreement,pooled_prefix_ppo_epochs
from .x_credit import CreditWindow,block_batches


class IndependentLearner:
    def __init__(self,architecture,actor,config):
        self.architecture=architecture;self.actor=actor;self.config=dict(config)
        self.version=0;self.world_ttis=0
        device=next(actor.parameters()).device
        initialize_phase4(actor)
        if architecture=='X':
            self.x_initial={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}
        # X evidence gate (x_evidence_gate.py): absent key = native per-cohort PPO, exactly as before.
        self.x_gate=XUpdateGate.from_config(config['x_update_gate']) if 'x_update_gate' in config else None
        if self.x_gate is not None and architecture!='X':
            raise ValueError('x_update_gate is an X-only learner option')
        self.x_block=[]
        # X per-decision credit (x_credit.py): absent key = native scalar advantage.
        self.x_credit=dict(config['x_credit']) if 'x_credit' in config else None
        if self.x_credit is not None:
            if architecture!='X':raise ValueError('x_credit is an X-only learner option')
            self.x_credit_lag=int(config['temporal']['ack_delay'])-1
            self.x_credit_cells=int(config['temporal']['active_cells'])
            self.x_credit_window=(CreditWindow(self.x_credit['block_cohorts']-1)
                                  if self.x_credit['baseline']=='window' else None)
        self.modules={'actor':actor};self.optimizers={}
        self.replay_generator=torch.Generator().manual_seed(config['seed']+10007)
        if architecture=='S':
            self.mpo=SampledMPOTrainer(actor,candidates=config['s_candidates'])
            initialize_phase4(self.mpo.twins)
            self.mpo.targets.load_state_dict(self.mpo.twins.state_dict())
            self.replay=WorldReplay(capacity=8192)
            from .native_schedule import MPOClock
            self.s_clock=MPOClock()
            self.teacher_initial=None
        else:
            if architecture=='X':
                self.critic=XPhysicalPrefixValue().to(device)
                initialize_phase4(self.critic)
                self.critic.reset_value_heads()
            else:
                self.critic=FullPoolNetworkValue(conditioned=architecture in ('R','T')).to(device)
                initialize_phase4(self.critic)
            self.modules['critic']=self.critic
            self.optimizers['actor']=torch.optim.Adam(actor.parameters(),lr=1e-4)
            self.optimizers['critic']=torch.optim.Adam(self.critic.parameters(),lr=2e-4)
        if architecture=='P':
            self.p_alpha=1.;self.p_labels=[];self.label_version=0;self.teacher_initial=None
        if architecture=='W':
            self.prices=WAdaptiveVMPOPrices(alpha_init=1.,epsilon_kl=.02*21).to(device)
            self.modules['prices']=self.prices
            self.optimizers['eta']=torch.optim.Adam([self.prices.raw_eta],lr=.01)
            self.optimizers['alpha']=torch.optim.Adam([self.prices.raw_alpha],lr=.01)

    def prepare_collection(self):
        if self.architecture=='W':self.actor.set_collection_step(self.world_ttis)
        self.actor.eval()

    def update(self,trajectory,frames,duals,*,tape=None,cohort_seed=None,dual_version=0):
        if self.architecture!=trajectory.architecture or not trajectory.terminal:
            raise ValueError('One architecture and a fully closed cohort required')
        reference=copy.deepcopy(self.actor).eval().requires_grad_(False)
        if self.architecture=='X' and self.x_credit is not None:
            # Per-decision credit replaces the critic baseline with leave-one-out / window baselines (x_credit.py), so
            # the zero-initialized X critic is neither evaluated nor fitted in this mode (it stays at its initial state).
            entropy=.001*max(0.,1-self.world_ttis/200000)
            actor,gate=self._x_credit_update(trajectory,duals,reference,entropy)
            result=dict(actor=actor,critic=[],critic_note='not used: per-decision credit baselines',x_gate=gate,
                        genuine_subset_decisions=None)
        elif self.architecture in ('R','X','T'):
            batch=freeze_prefix_batch(trajectory,frames,self.critic,duals,
                                      trace_lambda=self.config['gae_lambda'])
            entropy=.001*max(0.,1-self.world_ttis/200000)
            gate=None
            if self.x_gate is None:
                actor=prefix_ppo_epochs(self.actor,reference,self.optimizers['actor'],batch,
                                        epochs=self.config['epochs'],entropy_coefficient=entropy)
            else:
                actor,gate=self._x_gated_update(batch,reference,entropy)
            critic=fit_prefix_values(self.critic,self.optimizers['critic'],batch,epochs=self.config['epochs'])
            result=dict(actor=actor,critic=critic,frozen_value_absmax=float(batch.initial_values.abs().max()),x_gate=gate,
                genuine_subset_decisions=sum(e.component==0 for e in batch.examples) if self.architecture=='T' else None)
        elif self.architecture=='W':
            from dataclasses import asdict
            device=next(self.actor.parameters()).device
            with torch.no_grad():
                values=torch.stack([self.critic(f.to(device)).cpu().double() for f in frames])
            timeline=torch.cat((values,torch.zeros(1,21,44,dtype=torch.float64)))
            raw=completed_cohort_targets(trajectory,duals)
            targets=physical_boundary_gae(raw,timeline,trace_lambda=self.config['gae_lambda'])
            batch=make_w_physical_actor_batch(trajectory,duals,frozen_predecision_values=timeline,
                                             trace_lambda=self.config['gae_lambda'])
            steps=[]
            for _ in range(self.config['epochs']):
                step=w_adaptive_vmpo_step(actor=self.actor,reference=reference,
                    actor_optimizer=self.optimizers['actor'],prices=self.prices,
                    eta_optimizer=self.optimizers['eta'],alpha_optimizer=self.optimizers['alpha'],batch=batch)
                steps.append(asdict(step))
                if not step.accepted:break
            critic_before=copy.deepcopy(self.critic.state_dict())
            self.optimizers['critic'].zero_grad(set_to_none=True);total=0.
            for t,f in enumerate(frames):
                frame=f.to(device);prediction=self.critic(frame)
                loss=self.critic.loss(prediction*1024,targets.component_value_targets[t].to(prediction)*1024,frame)/len(frames)
                if not torch.isfinite(loss):raise ValueError('Nonfinite W value loss')
                loss.backward();total+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(self.critic.parameters(),1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite W value gradient')
            self.optimizers['critic'].step()
            result=dict(actor=steps,critic=dict(loss=total,gradient_norm=float(norm),
                changed_parameter_tensors=sum(not torch.equal(critic_before[k],v) for k,v in self.critic.state_dict().items())),frozen_value_absmax=float(values.abs().max()))
        elif self.architecture=='S':
            if self.config['mode']=='full-scale':
                from .s_training import cohort_replay_entries
                steps=[]
                for entry in cohort_replay_entries(trajectory,frames,self.version):
                    steps.extend(self.s_clock.append(entry,self.replay,self.mpo,duals,self.replay_generator))
                result=dict(world_ttis=self.s_clock.collected,updates=self.s_clock.updates,steps=steps)
            else:
                add_cohort_to_replay(self.replay,trajectory,frames,self.version)
                # Explicit reduced pilot warm fill. Full design requires 4096.
                warm=4096 if self.config['mode']=='full-scale' else 22
                if len(self.replay.entries)<warm:result=dict(warm_fill=len(self.replay.entries),warm_fill_target=warm)
                else:
                    entries=self.replay.sample(self.config['s_batch'],self.replay_generator)
                    result=self.mpo.update(entries,duals)
        elif self.architecture=='P':
            from .p_fit import fit_p
            result=fit_p(self,trajectory,frames,duals,reference,tape,cohort_seed,dual_version)
        else:
            raise ValueError('Unknown learner')
        self.version+=1;self.world_ttis+=len(frames)
        return result

    def _x_gated_update(self,batch,reference,entropy):
        """Collect the block's on-policy cohorts; update only on an agreed direction (see x_evidence_gate.py)."""
        gradient=surrogate_gradient(self.actor,batch,entropy_coefficient=entropy)
        self.x_block.append(dict(batch=batch,gradient=gradient,cohort=self.version))
        gate=dict(block_position=len(self.x_block),block_cohorts=self.x_gate.block_cohorts,alpha=self.x_gate.alpha,
                  cohort_gradient_norm=float(gradient.norm()),decision='collecting block')
        if len(self.x_block)<self.x_gate.block_cohorts:
            return [],gate
        block=self.x_block;self.x_block=[]
        test=sign_flip_agreement([b['gradient'] for b in block])
        gate.update(test,block_cohort_indices=[b['cohort'] for b in block])
        if test['p_value']>self.x_gate.alpha:
            gate['decision']='withheld: per-cohort update directions not distinguishable from sampling noise'
            return [],gate
        actor=pooled_prefix_ppo_epochs(self.actor,reference,self.optimizers['actor'],[b['batch'] for b in block],
                                       epochs=self.config['epochs'],entropy_coefficient=entropy)
        gate['decision']='pooled PPO update' if actor and actor[0].get('accepted') else 'pooled PPO rejected by trust guard'
        return actor,gate

    def _x_credit_update(self,trajectory,duals,reference,entropy):
        """Cell-immediate credit (x_credit.py) fed to the UNCHANGED native PPO / evidence-gate code paths.
        window: per-cohort native PPO with a baseline from the previous cohorts (native update schedule).
        block_loo: collect a block under the unchanged actor, leave-one-out baselines, optional evidence gate, pooled PPO."""
        cfg=self.x_credit;lag,A=self.x_credit_lag,self.x_credit_cells
        info=dict(estimator=cfg['estimator'],baseline=cfg['baseline'],lag=lag)
        if cfg['baseline']=='window':
            win=self.x_credit_window
            if not win.ready():
                win.push(trajectory,duals,lag=lag,active_cells=A)
                info['decision']='no baseline yet: first cohort only fills the baseline window'
                return [],info
            batch=win.batch(trajectory,duals,lag=lag,active_cells=A)
            win.push(trajectory,duals,lag=lag,active_cells=A)
            info.update(advantage_scale=batch.advantage_scale,
                        cohort_gradient_norm=float(surrogate_gradient(self.actor,batch,entropy_coefficient=entropy).norm()))
            actor=prefix_ppo_epochs(self.actor,reference,self.optimizers['actor'],batch,
                                    epochs=self.config['epochs'],entropy_coefficient=entropy)
            info['decision']='per-cohort PPO update' if actor and actor[0].get('accepted') else 'PPO rejected by trust guard'
            return actor,info
        self.x_block.append(dict(trajectory=trajectory,duals=duals.detach().cpu().clone(),cohort=self.version))
        info.update(block_position=len(self.x_block),block_cohorts=cfg['block_cohorts'],decision='collecting block')
        if len(self.x_block)<cfg['block_cohorts']:
            return [],info
        block=self.x_block;self.x_block=[]
        if any(not torch.equal(b['duals'],block[0]['duals']) for b in block):
            raise ValueError('Dual prices changed inside an X credit block')
        batches=block_batches([b['trajectory'] for b in block],block[0]['duals'],lag=lag,active_cells=A)
        test=sign_flip_agreement([surrogate_gradient(self.actor,b,entropy_coefficient=entropy) for b in batches])
        info.update(test,advantage_scale=batches[0].advantage_scale,block_cohort_indices=[b['cohort'] for b in block])
        if self.x_gate is not None:
            info['alpha']=self.x_gate.alpha
            if test['p_value']>self.x_gate.alpha:
                info['decision']='withheld: per-cohort update directions not distinguishable from sampling noise'
                return [],info
        actor=pooled_prefix_ppo_epochs(self.actor,reference,self.optimizers['actor'],batches,
                                       epochs=self.config['epochs'],entropy_coefficient=entropy)
        info['decision']='pooled PPO update' if actor and actor[0].get('accepted') else 'pooled PPO rejected by trust guard'
        return actor,info

    def commit_boundary(self):
        """Checkpoints are taken only between X gate blocks; a partial block is recollected on resume."""
        return not self.x_block

    def state_dict(self):
        if self.x_block:
            raise ValueError('X gate block in progress: checkpoint only at a block boundary')
        state=dict(modules={k:m.state_dict() for k,m in self.modules.items()},
                   optimizers={k:o.state_dict() for k,o in self.optimizers.items()},
                   version=self.version,world_ttis=self.world_ttis,
                   replay_rng=self.replay_generator.get_state())
        if self.architecture=='S':state.update(s_clock=vars(self.s_clock).copy(),mpo=self.mpo.state_dict(),replay=self.replay.state_dict(),teacher_initial=self.teacher_initial)
        if self.architecture=='X':state['x_initial']=self.x_initial
        if self.x_credit is not None and self.x_credit_window is not None:state['x_credit_window']=self.x_credit_window.state_dict()
        if self.architecture=='P':state.update(p_alpha=self.p_alpha,p_labels=self.p_labels,label_version=self.label_version,teacher_initial=self.teacher_initial)
        return state

    def load_state_dict(self,state):
        if set(state['modules'])!=set(self.modules) or set(state['optimizers'])!=set(self.optimizers):
            raise ValueError('Architecture checkpoint state mismatch')
        for k,m in self.modules.items():m.load_state_dict(state['modules'][k],strict=True)
        for k,o in self.optimizers.items():o.load_state_dict(state['optimizers'][k])
        self.version=state['version'];self.world_ttis=state['world_ttis']
        self.replay_generator.set_state(state['replay_rng'].cpu())
        if self.architecture=='X':
            self.x_initial=state.get('x_initial')
        if self.x_credit is not None and self.x_credit_window is not None:
            self.x_credit_window.load_state_dict(state['x_credit_window'])
        if self.architecture=='P':
            self.teacher_initial=state.get('teacher_initial')
            self.p_alpha=state['p_alpha'];self.p_labels=state['p_labels'];self.label_version=state['label_version']
        if self.architecture=='S':
            from .native_schedule import MPOClock
            self.s_clock=MPOClock(**state.get('s_clock',{}))
            self.s_clock.validate()
            self.teacher_initial=state.get('teacher_initial')
            self.mpo.load_state_dict(state['mpo']);self.replay.load_state_dict(state['replay'])
