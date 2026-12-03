"""Read-only matched S/X inference on frozen campaign weights; never resume training across runtimes."""
import argparse
import contextlib
import functools
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import torch
from oran_scheduler.rl.portfolio import s_actor, x_actor, x_bundles
from oran_scheduler.rl.portfolio.acceptance_checks import assert_held_out
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint
from oran_scheduler.rl.portfolio.network_models import initialize_phase4
from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal, TemporalWorld
from oran_scheduler.rl.portfolio.checkpoint_v2 import runtime_contract
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
from oran_scheduler.simulator.phase4_trace import GrantTrace
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.utils.repro_trace import digest

PARENT='38cb770271b991634466379f57c325ed8f8e18353f4ba88cb7d5ff02adaa31ce'
PREVIOUS_SX='e4b8a8f56c1dbca82054130e0c4c6a71aab9b8292b5b304d83f0c44c152471af'
FROZEN={'S':'8ad82183a7ee3def15fd720e6368432e8e319a69049cdaac3ad3ce63b48e0738',
        'X':'66ba1827c7c46b5c5cf2cc1e0d48ffc1ea0590f7da74a26c70fd9be9d8d0ebe5'}
MODELS={'S':s_actor.SConditionalActor,'X':x_actor.XCompletionBundleActor}

def file_hash(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def policies(arch,evidence,device,*,new_checkpoint=None,training_source=None):
    config=json.loads(Path(f'configs/temporal/{arch}.json').read_text())
    path=Path(new_checkpoint) if new_checkpoint else evidence/arch/'train/checkpoint.pt'
    sha=file_hash(path)
    src=source_fingerprint('.')
    if new_checkpoint is None and sha!=FROZEN[arch]:raise ValueError('Frozen file hash mismatch')
    cp=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    required=(source_fingerprint(training_source) if training_source else src) if new_checkpoint else PARENT
    if required not in (PARENT,PREVIOUS_SX,src):raise ValueError('Unexpected training source')
    if (cp['schema']!='phase4-cohort-checkpoint-v3' or cp['source_sha256']!=required
            or cp['config']!=config or cp['next_cohort']!=4 or cp['learner']['version']!=4):
        raise ValueError('Wrong source, configuration or training generation')
    bootstrap(config['seed'],arch)
    initial=MODELS[arch]().to(device)
    initialize_phase4(initial)
    state=cp['learner']
    if arch=='S':initial.load_state_dict(state['teacher_initial'],strict=True)
    if arch=='X':
        if state.get('x_initial') is not None:initial.load_state_dict(state['x_initial'])
        elif 'head.legacy_goal_scores' not in state['modules']['actor']:
            if hasattr(initial.head,'legacy_goal_scores'):initial.head.legacy_goal_scores.fill_(True)
    trained=MODELS[arch]().to(device)
    trained.load_state_dict(state['modules']['actor'],strict=True)
    for model in (initial,trained):model.eval().requires_grad_(False)
    same_runtime=(runtime_contract()==cp['runtime'] and str(device)==cp['training_device'])
    a,b=initial.state_dict(),trained.state_dict()
    info=dict(checkpoint=sha,training_source=required,runtime_matches=same_runtime,
        initial_origin=('saved post-demonstration' if arch=='S' else ('saved pre-PPO' if state.get('x_initial') is not None else 'regenerated in execution runtime')),
        initial_sha=digest(a),trained_sha=digest(b),weight_changes={k:float((b[k].double()-a[k].double()).abs().max()) for k in b})
    if digest({k:b[k] for k in state['modules']['actor']})!=digest(state['modules']['actor']):raise ValueError('Loaded actor tensors differ')
    return config,{'initial':initial,'trained':trained},info

@contextlib.contextmanager
def cir_memo(directory):
    """One seed/protocol/device per process. Store only original Sionna return values privately on disk."""
    if directory is None:
        yield
        return
    base=TemporalRadio._cir
    @functools.wraps(base)
    def memo(self,u,t,*,dense=False):
        if dense:return base(self,u,t,dense=True)
        key=(self.layout_seed,self.seed,self.device,self.p,u,t)
        path=Path(directory)/(hashlib.sha256(repr(key).encode()).hexdigest()+'.pt')
        if path.exists():return torch.load(path,weights_only=True,map_location=self.device)
        value=base(self,u,t)
        torch.save(value,path)
        return value
    TemporalRadio._cir=memo
    try:yield
    finally:TemporalRadio._cir=base

class Observer:
    def __init__(self,stream,detail):
        self.stream,self.detail=stream,detail
        self.cell=0
    def write(self,kind,**row):
        self.stream.write(json.dumps(dict(kind=kind,**row),allow_nan=False,separators=(',',':'))+'\n')
    def pre(self,model,args,kwargs):
        o=args[0]
        self.tti=o.tti_index
        self.calls=0
        self.active_cell=self.cell%2
        self.cell+=1
        self.write('public',tti=self.tti,cell=self.active_cell,ids=o.candidate_ids,
            eligible=o.eligible.tolist(),ranks=o.ranks.tolist(),available=(o.rbg[:,2]>.5).tolist(),
            report=o.radio_source_id,obs_sha=digest(o),rng_sha=digest(kwargs['generator'].get_state()),
            **(dict(prefix_bytes=args[1].raw_prefix_bytes.tolist()) if len(args)>1 else {}))
    def post(self,model,args,result):
        x=dict(goal=result.goal_actions.tolist(),bundle=result.bundle_actions.tolist(),proposals=result.proposals) if hasattr(result,'goal_actions') else {}
        self.write('allocation',tti=self.tti,cell=self.active_cell,actions=result.actions.tolist(),
            incidence=result.allocation.candidate_by_user_slot.tolist(),logp=float(result.logp),**x)
    def wrapper(self,original,family):
        def choose(logits,legal,*args,**kwargs):
            selected,lp,h=original(logits,legal,*args,**kwargs)
            z=logits.detach().reshape(-1,logits.shape[-1]);m=legal.reshape_as(z)
            prob=z.masked_fill(~m,-torch.inf).softmax(-1)
            winner=prob.argmax(-1)
            genuine=m.sum(-1)>1
            margin=z[:,0]-z[:,1:].masked_fill(~m[:,1:],-torch.inf).amax(-1) if z.shape[1]>1 else z[:,0]
            self.write('choice',tti=self.tti,cell=self.active_cell,call=self.calls,
                family=('goal' if z.shape[1]==41 else 'bundle') if family=='X-head' else family,
                legal_count=m.sum(-1).tolist(),selected=selected.reshape(-1).tolist(),greedy=winner.tolist(),
                p_zero=prob[:,0].tolist(),zero_margin=[float(v) if ok else None for v,ok in zip(margin,genuine)],
                **(dict(logits=z.tolist(),mask=m.tolist(),prob=prob.tolist()) if self.tti<self.detail else {}))
            self.calls+=1
            return selected,lp,h
        return choose
    @contextlib.contextmanager
    def attach(self,model):
        from unittest.mock import patch
        with contextlib.ExitStack() as stack:
            for mod,family in ((s_actor,'S-band'),(x_actor,'X-residual'),(x_bundles,'X-head')):
                stack.enter_context(patch.object(mod,'masked_choice',self.wrapper(mod.masked_choice,family)))
            a=model.register_forward_pre_hook(self.pre,with_kwargs=True)
            b=model.register_forward_hook(self.post)
            try:yield
            finally:a.remove();b.remove()

@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    args.out.mkdir(exist_ok=False,parents=True)
    source=source_fingerprint('.')
    with tempfile.TemporaryDirectory(dir=args.cache_dir) as temporary,cir_memo(temporary if args.memo else None):
        for arch in args.arch:
            config,actors,identity=policies(arch,args.evidence,args.device,new_checkpoint=args.checkpoint,training_source=args.training_source)
            assert_held_out([args.seed],config,4)
            atomic_json(args.out/f'{arch}-binding.json',dict(**identity,source=source,device=args.device,
                        runtime=runtime_contract(),seed=args.seed))
            for name in args.weights:
                for mode in args.modes:
                    key=f'{arch}-{name}-{mode}'
                    with gzip.open(args.out/f'{key}-decisions.jsonl.gz','wt') as file, gzip.open(args.out/f'{key}-phy.jsonl.gz','wt') as phy:
                        model=actors[name]; observer=Observer(file,args.detail)
                        with observer.attach(model):
                            metrics,_=collect_temporal(arch,model,TemporalProtocol(**config['temporal']),
                                device=args.device,layout_seed=args.seed,cohort_seed=args.seed,
                                prices=torch.full((21,43),.1,dtype=torch.float64),greedy=mode=='greedy',
                                record=False,trace=GrantTrace(phy))
                    atomic_json(args.out/f'{key}.json',metrics)
                    print(key,args.seed,metrics,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--arch',nargs='+',choices=('S','X'),default=['S','X'])
    p.add_argument('--weights',nargs='+',choices=('trained','initial'),default=['trained','initial'])
    p.add_argument('--modes',nargs='+',choices=('greedy','sampled'),default=['greedy','sampled'])
    p.add_argument('--checkpoint',type=Path,help='Four-cohort checkpoint trained on this exact source')
    p.add_argument('--training-source',type=Path,help='Verified original checkout for a separately retrained CPU reference')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--detail',type=int,default=1,help='TTIs with all raw logits, masks and probabilities; summaries at every TTI')
    p.add_argument('--memo',action='store_true',help='Share exact CIR values within this matched seed only')
    p.add_argument('--cache-dir',type=Path)
    args=p.parse_args()
    if args.checkpoint and len(args.arch)!=1:raise ValueError('Select one checkpoint architecture')
    run(args)
