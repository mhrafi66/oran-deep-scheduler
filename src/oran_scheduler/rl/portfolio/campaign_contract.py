"""Standard-library-only configuration, provenance and launch gates."""
from pathlib import Path
import hashlib
import json
import math

LEARNERS={'R':'prefix_ppo','S':'sampled_mpo','W':'vmpo',
          'X':'prefix_ppo','P':'causal_expert_iteration','T':'hierarchical_prefix_ppo'}
REQUIRED_EVIDENCE=('source_audit','torch_regressions','cuda_acceptance','resume_equivalence',
                   'matched_greedy_and_sampled','full_21_cell_physical','causal_planner')


def source_fingerprint(root):
    root=Path(root)
    paths=[]
    for folder in ('src','scripts','configs','tests'):
        paths += [p for p in (root/folder).rglob('*') if p.is_file() and
                  '__pycache__' not in p.parts and p.suffix in ('.py','.json','.slurm','.sh','.sbatch')]
    paths += [p for p in (root/'pyproject.toml',root/'requirements-phase4-cpu.txt') if p.exists()]
    h=hashlib.sha256()
    for p in sorted(paths):
        h.update(p.relative_to(root).as_posix().encode()+b'\0'+p.read_bytes()+b'\0')
    return h.hexdigest()


def validate_config(config):
    required={'schema','architecture','learner','mode','seed','active_cells','packet_bytes',
              'epochs','gae_lambda','dual_interval_world_ttis','max_cohorts','s_candidates','s_batch'}
    if 'temporal' in config:
        from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
        p=TemporalProtocol(**config['temporal'])
        if (p.active_cells,p.packet_bytes)!=(config['active_cells'],config['packet_bytes']):
            raise ValueError('World/config active cells or packet size mismatch')
        if config['mode']=='acceptance' and (p.total>32 or p.active_cells>3 or p.users>16):
            raise ValueError('Temporal acceptance bound exceeded')
        required.add('temporal')
    if config.get('architecture')=='X' and 'x_update_gate' in config:
        # Optional X-only learner option; validated by XUpdateGate.from_config at learner construction.
        required.add('x_update_gate')
        validate_x_update_gate(config['x_update_gate'])
    if config.get('architecture')=='X' and 'x_credit' in config:
        # Optional X-only per-decision credit assignment (rl/portfolio/x_credit.py); needs the temporal protocol for
        # the acknowledgement lag. A window baseline updates every cohort and cannot be combined with the block gate.
        required.add('x_credit')
        validate_x_credit(config['x_credit'])
        if 'temporal' not in config:raise ValueError('x_credit needs a temporal protocol (ack_delay)')
        if config['x_credit']['baseline']=='window' and 'x_update_gate' in config:
            raise ValueError('x_credit window baseline updates per cohort; the evidence gate needs block_loo')
        if 'x_update_gate' in config and config['x_update_gate']['block_cohorts']!=config['x_credit']['block_cohorts']:
            raise ValueError('x_credit block_cohorts must equal x_update_gate block_cohorts')
    if set(config)!=required:raise ValueError(f'Configuration keys differ: {set(config)^required}')
    if config['schema']!='phase4-integrated-v2':raise ValueError('Config schema')
    arch=config['architecture']
    if LEARNERS.get(arch)!=config['learner']:raise ValueError('Architecture/learning algorithm substitution')
    if config['mode'] not in ('acceptance','full-scale'):raise ValueError('Unknown campaign mode')
    for key in ('seed','active_cells','packet_bytes','epochs','dual_interval_world_ttis','max_cohorts','s_candidates','s_batch'):
        if type(config[key]) is not int or config[key]<0:raise ValueError(f'Invalid integer {key}')
    if not 1<=config['epochs']<=4 or config['s_candidates']<2 or config['s_batch']<1:
        raise ValueError('Invalid learner dimensions')
    if not math.isfinite(config['gae_lambda']) or not 0<=config['gae_lambda']<=1:
        raise ValueError('Physical lambda must be in [0,1]')
    if config['dual_interval_world_ttis']<1 or config['max_cohorts']<1:raise ValueError('Empty campaign')
    if config['packet_bytes'] not in (64,128,256):raise ValueError('Uncalibrated acceptance packet size')
    if config['mode']=='acceptance':
        if config['active_cells'] not in (2,3) or config['max_cohorts']>64:
            raise ValueError('Acceptance is bounded to 2/3 active cells and <=64 cohorts')
    elif config['active_cells']!=21:raise ValueError('Full scale requires 21 simultaneously active cells')
    return config


X_GATE_STATISTIC='sign-flip-unit-direction-v1'


def validate_x_update_gate(raw):
    """Standard-library validation of the optional X evidence gate (see rl/portfolio/x_evidence_gate.py)."""
    if not isinstance(raw,dict) or set(raw)!={'block_cohorts','alpha','statistic'}:
        raise ValueError('x_update_gate needs exactly block_cohorts, alpha and statistic')
    k,alpha=raw['block_cohorts'],raw['alpha']
    if type(k) is not int or not 2<=k<=16:raise ValueError('x_update_gate.block_cohorts must be an integer in [2, 16]')
    if type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<alpha<=.1:
        raise ValueError('x_update_gate.alpha must be in (0, 0.1]')
    if raw['statistic']!=X_GATE_STATISTIC:raise ValueError('Unknown x_update_gate statistic')
    # The identity sign pattern always counts, so the smallest attainable p-value is 2/2**K.
    if 2./2**k>alpha:raise ValueError('x_update_gate.block_cohorts too small to ever reach alpha')
    return raw


X_CREDIT_ESTIMATORS=('cell_immediate',)
X_CREDIT_BASELINES=('block_loo','window')


def validate_x_credit(raw):
    """Standard-library validation of the optional X per-decision credit (see rl/portfolio/x_credit.py)."""
    if not isinstance(raw,dict) or set(raw)!={'estimator','baseline','block_cohorts'}:
        raise ValueError('x_credit needs exactly estimator, baseline and block_cohorts')
    if raw['estimator'] not in X_CREDIT_ESTIMATORS or raw['baseline'] not in X_CREDIT_BASELINES:
        raise ValueError(f'x_credit estimator must be one of {X_CREDIT_ESTIMATORS}, baseline one of {X_CREDIT_BASELINES}')
    k=raw['block_cohorts']
    if type(k) is not int or not 2<=k<=16:raise ValueError('x_credit.block_cohorts must be an integer in [2, 16]')
    return raw


def require_full_scale_audit(root,audit_path):
    audit=json.loads(Path(audit_path).read_text())
    if (audit.get('auditor')!='GPT-6 Astra' or audit.get('verdict')!='PASS'
        or audit.get('source_sha256')!=source_fingerprint(root)
        or audit.get('unresolved_blockers')!=[]
        or any(audit.get('evidence',{}).get(k) is not True for k in REQUIRED_EVIDENCE)):
        raise RuntimeError('Full-scale training BLOCKED: complete evidence and independent Astra PASS for this exact source are required')


def atomic_json(path,data):
    import os
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.incomplete')
    with tmp.open('w') as stream:
        json.dump(data,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
        stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)
