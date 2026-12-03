"""RWT real-physical training runtime; strict separated bounded and extended campaign schemas."""
import copy
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import math
import os
import tempfile
import time
import torch
from .curriculum import Curriculum
from .learner import RWTLearner
from .collection import collect
from ..checkpoint_v2 import pack,unpack,runtime_contract
from ..campaign_contract import source_fingerprint,atomic_json
from oran_scheduler.utils.physical_rng import bootstrap,capture_rng,restore_rng
from oran_scheduler.utils.event_rng import event_seed
from oran_scheduler.utils.repro_trace import digest
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol


def validate(config):
    fields={'schema','architecture','seed','cohorts','epochs','gae_lambda','temporal','d1','d2',
            'imitation_steps','imitation_lr','imitation_weight','teacher_value_warmstart',
            'teacher','curriculum','evaluation_seeds'}
    if set(config)!=fields or config['schema'] not in ('rwt-pf-temporal-v1','rwt-pf-temporal-scale-v1','rwt-pf-temporal-scale21-v1'): raise ValueError('Unknown RWT configuration')
    if config['architecture'] not in ('R','W','T'): raise ValueError('RWT scope only')
    p=TemporalProtocol(**config['temporal'])
    # Preserve the original pilot gate byte-for-byte in meaning. Explicitly
    # separate longer 15/18-cell, 40-UE runs, with a finite workload cap.
    if config['schema']=='rwt-pf-temporal-v1':
        if not 3<=config['cohorts']<=5 or p.total*config['cohorts']>80 or p.total>16 or p.active_cells>3 or p.users>16 or p.prbs!=18:
            raise ValueError('Bounded engineering pilot limits exceeded')
    else:
        if not 8<=config['cohorts']<=1024 or p.total*config['cohorts']>16384:
            raise ValueError('Extended campaign budget exceeds 16384 main TTIs')
        if p.active_cells not in (15,18)+((21,) if config['schema']=='rwt-pf-temporal-scale21-v1' else ()) or p.users!=40 or p.prbs!=18 or p.total!=16:
            raise ValueError('Extended protocol must have 15/18 active cells, 40 UEs, 18 PRBs and 16-TTI closed episodes')
        # Campaign21 (2026-11-29): separate schema for the pooled 21-active-cell campaign; scale-v1 unchanged.
        if (config['schema']=='rwt-pf-temporal-scale21-v1')!=(p.active_cells==21):
            raise ValueError('scale21 schema requires exactly 21 active cells (and 21 cells require scale21)')
    if config['architecture']=='T' and p.users<=10: raise ValueError('T pilot requires >10 admitted UEs')
    if config['gae_lambda'] not in (.95,1.): raise ValueError('Only frozen GAE .95 or explicit MC control')
    if config['epochs'] not in range(1,5) or config['imitation_steps'] not in range(1,9):raise ValueError('Invalid epochs')
    if config['teacher'] not in ('SU-PF','MU-PF'):raise ValueError('Unknown teacher')
    for k in ('imitation_lr','imitation_weight'):
        if not isinstance(config[k],(int,float)) or not math.isfinite(config[k]) or config[k]<=0:raise ValueError(k)
    for k in ('d1','d2','teacher_value_warmstart'):
        if type(config[k]) is not bool:raise ValueError(k)
    if config['teacher_value_warmstart'] and not (config['d1'] and config['d2']):raise ValueError('Teacher value warmstart needs D1+D2')
    if len(set(config['evaluation_seeds']))!=len(config['evaluation_seeds']) or not 1<=len(config['evaluation_seeds'])<=6:
        raise ValueError('Distinct held-out seeds required')
    if any(type(s) is not int or s<0 for s in [config['seed'],*config['evaluation_seeds']]): raise ValueError('Invalid seed')
    schedule=Curriculum(config['cohorts'],enabled=config['d1'],**config['curriculum'])
    if any(schedule.phase(i)['teacher_episodes']>8 for i in range(config['cohorts'])):
        raise ValueError('Teacher budget exceeds bounded pilot limit')
    training={seed_for(config,'actor',i) for i in range(config['cohorts'])}
    training|={seed_for(config,'teacher',i,j) for i in range(config['cohorts']) for j in range(20)}
    if training & set(config['evaluation_seeds']):raise ValueError('Evaluation/training seed reuse')
    return p


def seed_for(config,kind,cohort,episode=0):
    return event_seed(config['seed'],'rwt-v1',kind,cohort,episode)%(2**31-1)


def make_actor(arch,device):
    from oran_scheduler.rl.phase6_r_actor import RRelationalActor
    from ..w_actor import WWholeGroupActor
    from ..t_subset import TTwoLevelPrototype
    return {'R':RRelationalActor,'W':WWholeGroupActor,'T':TTwoLevelPrototype}[arch]().to(device)


class Pilot:
    def __init__(self,config,root,device):
        self.protocol=validate(config);self.config=config;self.root=Path(root);self.device=str(torch.device(device))
        bootstrap(config['seed'],config['architecture'])
        self.learner=RWTLearner(config['architecture'],make_actor(config['architecture'],device),config)
        self.curriculum=Curriculum(config['cohorts'],enabled=config['d1'],**config['curriculum'])
        self.initial=copy.deepcopy(self.learner.actor.state_dict())
        self.initial_critic=copy.deepcopy(self.learner.critic.state_dict())
        self.prices=torch.full((21,43),.1,dtype=torch.float64)
        self.rows=[];self.teacher_ttis=0
        self.contract=dict(schema='rwt-cohort-v1',source_sha256=source_fingerprint(root),config=config,
                           device=self.device,runtime=runtime_contract())

    def save(self,path):
        path=Path(path)
        if path.exists():raise FileExistsError(path)
        if self.curriculum.next_cohort!=self.learner.version:raise ValueError('Not a committed actor cohort boundary')
        payload=dict(contract=self.contract,learner=self.learner.state_dict(),curriculum=self.curriculum.state_dict(),
                     initial=self.initial,initial_critic=self.initial_critic,prices=self.prices,reports=self.rows,teacher_ttis=self.teacher_ttis,rng=capture_rng())
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp=Path(f.name)
            try:
                torch.save(pack(payload),f);f.flush();os.fsync(f.fileno());os.replace(temp,path)
            finally: temp.unlink(missing_ok=True)

    def load(self,path):
        data=unpack(torch.load(path,map_location='cpu',weights_only=True))
        # No inventory exception and no environment/source substitution.
        if data['contract']!=self.contract:raise ValueError('Strict source/config/device/runtime provenance mismatch')
        self.learner.load_state_dict(data['learner']);self.curriculum.load_state_dict(data['curriculum'])
        if self.curriculum.next_cohort!=self.learner.version:raise ValueError('Invalid resume boundary')
        self.initial=data['initial'];self.initial_critic=data['initial_critic'];self.prices=data['prices'];self.rows=data['reports'];self.teacher_ttis=data['teacher_ttis']
        restore_rng(data['rng'])

    def cohort(self,output):
        i=self.curriculum.next_cohort;phase=self.curriculum.phase();learn=self.learner
        learn.prepare_collection();teacher_rows=[]
        for j in range(phase['teacher_episodes']):
            data=collect(learn.architecture,learn.actor,self.protocol,seed=seed_for(self.config,'teacher',i,j),
                layout_seed=self.config['seed'],prices=self.prices,device=self.device,
                origin='teacher_demonstration_data',teacher=self.config['teacher'])
            step=dict(metrics=data.metrics,imitation=learn.imitate(data,factor=phase['imitation_factor']))
            if i==0 and self.config['teacher_value_warmstart']:
                step['value_target_policy']='teacher-policy closed-cohort MC initialization; subsequent fresh actor GAE adapts'
                step['critic']=learn.teacher_values(data)
            atomic_json(output/f'teacher_{i:03d}_{j:02d}.json',step)
            teacher_rows.append(dict(seed=data.metrics['seed'],timely_fraction=data.metrics['timely_fraction'],
                                     imitation=step['imitation'],critic=step.get('critic',[])))
            self.teacher_ttis+=self.protocol.total
            del data
        # Freeze only AFTER the latest imitation; actor trajectory has exclusively
        # this policy's continuation. Never fit a teacher action with a PPO ratio.
        data=collect(learn.architecture,learn.actor,self.protocol,seed=seed_for(self.config,'actor',i),
            layout_seed=self.config['seed'],prices=self.prices,device=self.device)
        from .diagnostics import preference_probe
        before=preference_probe(learn.actor,data.trajectory)
        update=learn.actor_update(data,self.prices)
        for step in update.get('actor',[]):
            if not step['accepted'] and 'reason' not in step:
                step['reason']='post-update exact categorical KL guard' if learn.architecture=='W' else 'post-update world KL / log-ratio guard'
        after=preference_probe(learn.actor,data.trajectory)
        changed=sum(a['action']!=b['action'] for a,b in zip(before,after))
        row=dict(cohort=i,phase=phase,teacher=teacher_rows,update=update,metrics=data.metrics,
                 probe_before=before,probe_after=after,fixed_history_greedy_decisions_changed=changed,
                 main_physical_ttis=learn.world_ttis,teacher_physical_ttis=self.teacher_ttis,
                 actor_state_sha256=digest(learn.actor.state_dict()))
        atomic_json(output/f'cohort_{i:03d}.json',row)
        self.rows.append({k:v for k,v in row.items() if k not in ('probe_before','probe_after')})
        self.curriculum.next_cohort+=1
        return row


def evaluate(pilot,output,*,one_seed=False):
    """Matched frozen initial/trained actors plus identical SU/MU classicals."""
    rng=capture_rng();rows=[];arch=pilot.config['architecture']
    try:
        seeds=pilot.config['evaluation_seeds'][:1] if one_seed else pilot.config['evaluation_seeds']
        labels=('initial_greedy','initial_sampled','trained_greedy','trained_sampled','SU-PF','MU-PF')
        if arch=='T':labels+=('trained_pf_shortlist_greedy',)
        for seed in seeds:
            for label in labels:
                actor=copy.deepcopy(pilot.learner.actor).eval()
                if label.startswith('initial'):actor.load_state_dict(pilot.initial,strict=True)
                # W deployment removes the declared exploration prior equally for
                # initial and trained controls. Training logs retain prior strength.
                if arch=='W':actor.set_collection_step(int(actor.prior_anneal_ttis))
                teacher=label if label in ('SU-PF','MU-PF') else None
                data=collect(arch,actor,pilot.protocol,seed=seed,layout_seed=seed,prices=pilot.prices,
                    device=pilot.device,origin='evaluation',greedy=label.endswith('greedy'),teacher=teacher,keep_frames=teacher is None,
                    pf_shortlist=label=='trained_pf_shortlist_greedy')
                calibration={}
                if teacher is None:
                    from ..prefix_training import initial_prefix
                    from ..physical_returns import completed_cohort_targets
                    critic=copy.deepcopy(pilot.learner.critic).eval()
                    if label.startswith('initial'):critic.load_state_dict(pilot.initial_critic,strict=True)
                    with torch.no_grad():
                        v=torch.stack([critic(f.to(pilot.device),initial_prefix(r).to(pilot.device)) if arch in ('R','T')
                            else critic(f.to(pilot.device)) for f,r in zip(data.frames,data.trajectory.records)]).cpu().double()
                    raw=completed_cohort_targets(data.trajectory,pilot.prices)
                    calibration=dict(critic_mc_component_mse=(v-raw.component_returns).square().mean((0,1)).tolist(),
                        critic_prediction=v.tolist(),actual_mc_returns=raw.component_returns.tolist(),
                        target_policy=label+' empirical closed-cohort MC; no fitting',
                        policy_value_caveat='Greedy/PF-shortlist return is a deployment-policy diagnostic, not the sampled training-policy value target.')
                row=dict(label=label,architecture=arch,checkpoint_source=pilot.contract['source_sha256'],
                         w_deployment_prior_zero=arch=='W',**data.metrics,**calibration)
                atomic_json(output/f'{label}_{seed}.json',row);rows.append(row)
        atomic_json(output/'summary.json',dict(architecture=arch,config=pilot.config,
            source_sha256=pilot.contract['source_sha256'],evaluation_physical_ttis=sum(r['physical_ttis'] for r in rows),
            rows=[{k:v for k,v in r.items() if k not in ('actions','decisions','grants','feedback','original_packets')} for r in rows]))
    finally:restore_rng(rng)
    return rows
