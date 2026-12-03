"""R/T prefix PPO and W V-MPO remain native; opt-in value initialization/units."""
import copy
from dataclasses import asdict, replace
import torch
from ..integrated_training import IndependentLearner
from ..network_models import FullPoolNetworkValue
from ..prefix_training import freeze_prefix_batch, prefix_ppo_epochs, fit_prefix_values
import os as _os
if _os.environ.get('ORAN_RT_CRITIC_IMPL', 'reference') != 'reference':
    # Opt-in fast R/T critic workloads (critic_fast.py); default keeps the original functions above.
    from ..critic_fast import select as _select_critic
    freeze_prefix_batch, fit_prefix_values = _select_critic(_os.environ['ORAN_RT_CRITIC_IMPL'])
if _os.environ.get('ORAN_W_ACTOR_IMPL', 'reference') != 'reference' or _os.environ.get('ORAN_W_VMPO_IMPL', 'reference') != 'reference':
    # Opt-in exact W training accelerations (w_train_fast.py); default keeps the original W functions.
    from ..w_train_fast import install as _install_w_train_fast
    _install_w_train_fast()
from ..physical_returns import completed_cohort_targets, physical_boundary_gae
from ..w_physical_vmpo import make_w_physical_actor_batch
from ..w_adaptive_vmpo import w_adaptive_vmpo_step
from ..learning_core import w_vmpo_objectives


class PhysicalUnitValue(FullPoolNetworkValue):
    """Same full-pool V64, with zero final heads and a fixed reversible unit map.

    Returns physical bits/1e6 units. All 44 components use the SAME factor;
    the existing loss multiplier 1024 now trains raw network-unit outputs.
    No reward change, per-cost standardization, or adaptive running statistics.
    """
    def reset_heads(self):
        for head in (self.reward,self.ue_cost,self.classes):
            torch.nn.init.zeros_(head[-1].weight)
            torch.nn.init.zeros_(head[-1].bias)

    def forward(self, frame, prefix=None):
        return super().forward(frame,prefix)/1024.


def statistics(tensor):
    x=torch.as_tensor(tensor).detach().double().flatten()
    if not x.numel(): return dict(count=0)
    if not bool(torch.isfinite(x).all()): raise ValueError('Nonfinite diagnostic')
    return dict(count=x.numel(),mean=float(x.mean()),std=float(x.std(unbiased=False)),
                min=float(x.min()),max=float(x.max()),positive_fraction=float((x>0).double().mean()))


class RWTLearner(IndependentLearner):
    def __init__(self,architecture,actor,config):
        if architecture not in ('R','W','T'): raise ValueError('RWT scope only')
        super().__init__(architecture,actor,config)
        if config['d2']:
            # Copy initial representation to isolate head/unit changes.
            model=PhysicalUnitValue(conditioned=architecture in ('R','T')).to(next(actor.parameters()).device)
            model.load_state_dict(self.critic.state_dict(),strict=True)
            model.reset_heads()
            self.critic=model; self.modules['critic']=model
            self.optimizers['critic']=torch.optim.Adam(model.parameters(),lr=2e-4)
        self.optimizers['imitation']=torch.optim.Adam(actor.parameters(),lr=config['imitation_lr'])

    def imitate(self,data,*,factor):
        data.require_teacher()
        if not 0 < factor <= 1: raise ValueError('No imitation after withdrawal')
        opt=self.optimizers['imitation']
        for group in opt.param_groups: group['lr']=self.config['imitation_lr']*factor
        snapshots=[s for r in data.trajectory.records for s in r.actors.values()]
        denominators=[]
        for s in snapshots:
            trace=s.native_trace.allocation_trace if self.architecture=='T' else s.native_trace
            denominators.append(int(trace.legal_masks[...,1:].any(-1).sum())+int(self.architecture=='T' and s.genuine[0]))
        denominator=sum(denominators)
        if not denominator: return [dict(skipped=True,reason='No genuine teacher decisions')]
        from .diagnostics import stop_gradient_alignment
        chosen=next((s for s in snapshots if bool(s.genuine.any())),None)
        alignment=stop_gradient_alignment(self.actor,chosen) if chosen is not None else None
        rows=[]
        for _ in range(self.config['imitation_steps']):
            opt.zero_grad(set_to_none=True); total=0.
            for snap in snapshots:
                trace=snap.replay(self.actor)
                # Forced padding is probability-one and contributes exactly 0.
                loss=-trace.logp*self.config['imitation_weight']/denominator
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite teacher likelihood')
                loss.backward();total+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(self.actor.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rows.append(dict(loss=total,gradient_norm=float(norm),learning_rate=opt.param_groups[0]['lr'],
                             genuine_labels=denominator,source='teacher_demonstration_data',stop_gradient_alignment=alignment))
        return rows

    def teacher_values(self,data):
        """Explicit teacher-policy MC initialization, never actor-policy truth."""
        data.require_teacher()
        if not self.config['teacher_value_warmstart']: return []
        if self.architecture in ('R','T'):
            batch=freeze_prefix_batch(data.trajectory,data.frames,self.critic,
                torch.full((21,43),.1,dtype=torch.float64),trace_lambda=1.)
            return fit_prefix_values(self.critic,self.optimizers['critic'],batch,epochs=1)
        raw=completed_cohort_targets(data.trajectory,torch.full((21,43),.1,dtype=torch.float64))
        return self.fit_w_values(data.frames,raw.component_returns,1)

    def fit_w_values(self,frames,targets,epochs):
        device=next(self.critic.parameters()).device; opt=self.optimizers['critic']; rows=[]
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True);total=0.
            for f,y in zip(frames,targets):
                frame=f.to(device);pred=self.critic(frame)
                loss=self.critic.loss(pred*1024.,y.to(pred)*1024.,frame)/len(frames)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite W critic loss')
                loss.backward(); total+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(self.critic.parameters(),1.,error_if_nonfinite=True)
            opt.step(); rows.append(dict(loss=total,gradient_norm=float(norm)))
        return rows

    def actor_update(self,data,duals):
        data.require_actor()
        if not self.config['d2']:
            # Baseline and D1-only native update are byte-preserved original code.
            if self.architecture in ('R','T'):
                b=freeze_prefix_batch(data.trajectory,data.frames,self.critic,duals,trace_lambda=self.config['gae_lambda'])
                values,targets=b.initial_values,b.targets
                advantages=list(b.advantages.values())
            else:
                device=next(self.critic.parameters()).device
                with torch.no_grad():values=torch.stack([self.critic(f.to(device)).cpu().double() for f in data.frames])
                timeline=torch.cat((values,torch.zeros(1,21,44,dtype=torch.float64)))
                raw=completed_cohort_targets(data.trajectory,duals)
                target=physical_boundary_gae(raw,timeline,trace_lambda=self.config['gae_lambda'])
                targets=target.component_value_targets
                advantages=make_w_physical_actor_batch(data.trajectory,duals,frozen_predecision_values=timeline,
                    trace_lambda=self.config['gae_lambda']).scalar_advantages
            result=super().update(data.trajectory,data.frames,duals)
            result['diagnostics']=dict(advantage=statistics(advantages),values=statistics(values),targets=statistics(targets),
                component_mse_before=(values-targets).square().mean((0,1)).tolist())
            return result
        reference=copy.deepcopy(self.actor).eval().requires_grad_(False)
        arch=self.architecture
        if arch in ('R','T'):
            batch=freeze_prefix_batch(data.trajectory,data.frames,self.critic,duals,trace_lambda=self.config['gae_lambda'])
            actor=prefix_ppo_epochs(self.actor,reference,self.optimizers['actor'],batch,epochs=self.config['epochs'],
                                  entropy_coefficient=.001*max(0.,1-self.world_ttis/200000))
            critic=fit_prefix_values(self.critic,self.optimizers['critic'],batch,epochs=self.config['epochs'])
            diagnostics=dict(advantage=statistics(list(batch.advantages.values())),
                             values=statistics(batch.initial_values),targets=statistics(batch.targets),
                             component_mse_before=(batch.initial_values-batch.targets).square().mean((0,1)).tolist())
        else:
            device=next(self.actor.parameters()).device
            with torch.no_grad(): values=torch.stack([self.critic(f.to(device)).cpu().double() for f in data.frames])
            timeline=torch.cat((values,torch.zeros(1,21,44,dtype=torch.float64)))
            raw=completed_cohort_targets(data.trajectory,duals)
            target=physical_boundary_gae(raw,timeline,trace_lambda=self.config['gae_lambda'])
            batch=make_w_physical_actor_batch(data.trajectory,duals,frozen_predecision_values=timeline,
                                               trace_lambda=self.config['gae_lambda'])
            actor=[]
            for _ in range(self.config['epochs']):
                step=w_adaptive_vmpo_step(actor=self.actor,reference=reference,actor_optimizer=self.optimizers['actor'],
                    prices=self.prices,eta_optimizer=self.optimizers['eta'],alpha_optimizer=self.optimizers['alpha'],batch=batch)
                row=asdict(step)
                a=batch.scalar_advantages.float().to(device)
                _,_,_,_,weights=w_vmpo_objectives(torch.zeros_like(a),a,self.prices.eta().detach(),
                    torch.zeros_like(a),self.prices.alpha().detach())
                row['elite_ess']=float(1/weights.square().sum());actor.append(row)
                if not step.accepted: break
            critic=self.fit_w_values(data.frames,target.component_value_targets,self.config['epochs'])
            diagnostics=dict(advantage=statistics(batch.scalar_advantages),values=statistics(values),
                             targets=statistics(target.component_value_targets),
                             component_mse_before=(values-target.component_value_targets).square().mean((0,1)).tolist())
        self.version+=1;self.world_ttis+=len(data.frames)
        return dict(actor=actor,critic=critic,diagnostics=diagnostics,
                    target_policy='frozen fresh actor; physical GAE; no teacher samples')
