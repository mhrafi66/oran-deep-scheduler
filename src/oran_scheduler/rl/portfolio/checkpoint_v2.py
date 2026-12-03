"""Atomic cohort-boundary checkpoints with strict source/config/RNG binding.

No live simulator state is omitted mid-episode: saving is allowed only AFTER
closure. The next cohort is rebuilt from the recorded deterministic seed plan.
Replay dataclasses use a fixed allowlist and weights_only=True deserialization.
"""
from dataclasses import fields,is_dataclass
from pathlib import Path
import os
import math
from oran_scheduler.utils.physical_rng import capture_rng as rng_state, restore_rng, runtime_rng_contract
import torch


def _registry():
    from .network_models import PublicWorldFrame
    from .s_training import WorldReplayEntry
    from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors
    from oran_scheduler.rl.phase6_r_network_critic import RPublishedCellLinks
    from oran_scheduler.rl.phase6_r_actor import RObservation
    return {c.__name__:c for c in (RObservation,PublicWorldFrame,WorldReplayEntry,Phase4CausalTensors,RPublishedCellLinks)}


def pack(value):
    if is_dataclass(value):
        name=type(value).__name__
        if name not in _registry():raise TypeError(f'Unregistered checkpoint class {name}')
        return {'__dataclass__':name,'fields':{f.name:pack(getattr(value,f.name)) for f in fields(value)}}
    if isinstance(value,dict):return {k:pack(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(pack(v) for v in value)
    if isinstance(value,list):return [pack(v) for v in value]
    if isinstance(value,torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
            raise ValueError('Refusing to checkpoint nonfinite tensor state')
        return value.detach().cpu()
    if type(value) is float and not math.isfinite(value):
        raise ValueError('Refusing to checkpoint nonfinite scalar')
    if value is None or type(value) in (int,float,bool,str):return value
    raise TypeError(f'Unsupported checkpoint object {type(value)}')


def unpack(value):
    if isinstance(value,dict):
        if '__dataclass__' in value:
            if set(value)!= {'__dataclass__','fields'} or value['__dataclass__'] not in _registry():
                raise ValueError('Unknown checkpoint object')
            return _registry()[value['__dataclass__']](**unpack(value['fields']))
        return {k:unpack(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(unpack(v) for v in value)
    if isinstance(value,list):return [unpack(v) for v in value]
    return value


def runtime_contract():
    """Bind resume to numerical dependencies and deterministic GPU settings."""
    import importlib.metadata
    import platform
    versions={}
    for name in ('numpy','torch','sionna','scipy','tensorflow'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    devices=[]
    for i in range(torch.cuda.device_count()):
        prop=torch.cuda.get_device_properties(i)
        devices.append(dict(name=prop.name,capability=[prop.major,prop.minor],
                            total_memory=prop.total_memory))
    import hashlib
    distributions=sorted((d.metadata.get('Name','').lower(),d.version) for d in importlib.metadata.distributions())
    environment_hash=hashlib.sha256(repr(distributions).encode()).hexdigest()
    return dict(physical_rng=runtime_rng_contract(), installed_distributions_sha256=environment_hash,torch_threads=torch.get_num_threads(),
        numerical_build_sha256=hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        python=platform.python_version(),packages=versions,
        torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        devices=devices,deterministic=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        python_hash_seed=os.environ.get('PYTHONHASHSEED'))


def save_checkpoint(path,*,source_hash,config,learner,duals,next_cohort,reports,dual_reports,next_dual_at):
    if next_cohort!=learner.version:raise ValueError('Only a completed cohort boundary may be checkpointed')
    payload=dict(schema='phase4-cohort-checkpoint-v3',source_sha256=source_hash,config=config,
        training_device=str(next(learner.actor.parameters()).device),
        torch_version=str(torch.__version__),runtime=runtime_contract(),learner=learner.state_dict(),duals=duals.state_dict(),
        next_cohort=next_cohort,next_dual_at=next_dual_at,reports=reports,dual_reports=dual_reports,rng=rng_state())
    path=Path(path);tmp=path.with_suffix('.incomplete')
    with tmp.open('wb') as stream:
        torch.save(pack(payload),stream);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)


def load_checkpoint(path,*,source_hash,config,learner,duals):
    payload=unpack(torch.load(path,map_location='cpu',weights_only=True))
    if (payload.get('schema')!='phase4-cohort-checkpoint-v3' or payload.get('source_sha256')!=source_hash
        or payload.get('training_device')!=str(next(learner.actor.parameters()).device)
        or payload.get('config')!=config or payload.get('torch_version')!=str(torch.__version__)
        or payload.get('runtime')!=runtime_contract()):
        raise ValueError('Checkpoint source, configuration or numerical runtime/determinism mismatch')
    learner.load_state_dict(payload['learner']);duals.load_state_dict(payload['duals'])
    if payload['next_cohort']!=learner.version:raise ValueError('Checkpoint boundary mismatch')
    restore_rng(payload['rng'])
    return payload
