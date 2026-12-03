"""Assess service on the six fixed scenarios independently of historical replay and continuation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json, source_fingerprint

PILOT=(22490017,22491026,22492035,22493044)
FRESH=(23590019,23591028)
ARMS={(w,m) for w in ('initial','trained') for m in ('greedy','sampled')}
COUNTS=('offered_bytes','timely_bytes','failed_bytes','scheduled_user_rbg_assignments')

def read(path):
    return json.loads(path.read_text())

def assess(root,arch,source,checkpoint,runtime,device,reference):
    report=dict(architecture=arch,source_sha256=source,checkpoint_sha256=checkpoint,
        runtime=runtime,required_device=device,comparison_checkpoint=reference,
        qualification='CUDA recovery' if device=='cuda:0' else 'CPU diagnostic only',
        thresholds=dict(required_seeds=list(PILOT+FRESH),trained_greedy_min_assignments_per_seed=1,
            trained_greedy_min_timely_bytes_per_seed=1,strictly_positive_mean_greedy_gain_in_each_split=True),
        scenarios=[],errors=[])
    total_errors=report['errors'];gains={}
    if device=='cuda:0' and (not runtime.get('cuda') or not runtime.get('devices') or not runtime.get('deterministic')):
        total_errors.append('Missing deterministic CUDA runtime')
    for seed in PILOT+FRESH:
        result=dict(seed=seed,arms={},errors=[]);report['scenarios'].append(result)
        try:
            folder=root/'paired'/str(seed)
            binding=read(folder/'candidate'/arch/(arch+'-binding.json'))
            if (binding['source']!=source or binding['training_source']!=source or binding['checkpoint']!=checkpoint
                or binding['device']!=device or binding['seed']!=seed or binding['runtime']!=runtime or binding['runtime_matches'] is not True):
                raise ValueError('Candidate binding mismatch')
            rows=read(folder/'matched.json');require={}
            for arm,sha in [('candidate',checkpoint),('baseline',reference)]:
                peer=read(folder/arm/arch/(arch+'-binding.json'))
                if (peer['checkpoint']!=sha or peer['seed']!=seed or peer['device']!=device or
                    peer['runtime']!=runtime or peer['runtime_matches'] is not True):
                    raise ValueError(f'{arm} evaluation runtime or checkpoint mismatch')
                records={}
                for r in rows:
                    if r['arch']!=arch or r['arm']!=arm:continue
                    key=(r['weights'],r['mode'])
                    if r['seed']!=seed or r['checkpoint']!=sha or key in records:raise ValueError('Mismatched or duplicate observation')
                    m={k:r[k] for k in COUNTS}
                    if (any(type(i)!=int or i<0 for i in m.values()) or m['offered_bytes']<=0
                        or m['timely_bytes']+m['failed_bytes']!=m['offered_bytes'] or r['physical_ttis']!=16):
                        raise ValueError('Invalid bounded physical result')
                    records[key]=m
                if set(records)!=ARMS:raise ValueError('Incomplete initial/trained × greedy/sampled matrix')
                require[arm]=records
                result['arms'][arm]={'-'.join(key):m for key,m in records.items()}
            denominators={m['offered_bytes'] for records in require.values() for m in records.values()}
            if len(denominators)!=1:raise ValueError('Unmatched offered bytes')
            result['offered_bytes']=denominators.pop()
            g=require['candidate']['trained','greedy']
            if g['scheduled_user_rbg_assignments']==0:result['errors'].append('zero trained greedy assignments')
            if g['timely_bytes']==0:result['errors'].append('zero trained greedy timely bytes')
            gains[seed]=(g['timely_bytes']-require['baseline']['trained','greedy']['timely_bytes'])/result['offered_bytes']
            result['complete']=True
        except (KeyError,ValueError,TypeError,OSError) as exc:
            result['errors'].append(str(exc));result['complete']=False
    report['complete_seeds']=sum(r['complete'] for r in report['scenarios'])
    report['failed_seeds']=sum(bool(r['errors']) for r in report['scenarios'])
    report['greedy_gain_pp']={}
    for name,seeds in [('pilot',PILOT),('fresh',FRESH)]:
        if all(seed in gains for seed in seeds):
            gain=100*sum(gains[s] for s in seeds)/len(seeds)
            report['greedy_gain_pp'][name]=gain
            if gain<=0:total_errors.append(f'{name}: no positive paired mean greedy gain')
    report['passed']=not total_errors and report['failed_seeds']==0
    return report

def digest_file(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path);p.add_argument('--arch',required=True,choices=('X','S'))
    p.add_argument('--reference-checkpoint',required=True,type=Path);p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    a=p.parse_args();root=a.root;training=root/'candidate'/a.arch
    report=dict(passed=False,architecture=a.arch,source_sha256=source_fingerprint('.'),required_device=a.device,errors=[])
    try:
        import torch
        cp=training/'checkpoint.pt';payload=torch.load(cp,map_location='cpu',mmap=True,weights_only=True)
        runtime=read(training/'runtime.json')
        if (payload['source_sha256']!=report['source_sha256'] or payload['training_device']!=a.device
            or payload['next_cohort']!=4 or payload['config']['architecture']!=a.arch or payload['runtime']!=runtime):
            raise ValueError('Checkpoint generation, device, architecture, runtime or source mismatch')
        report=assess(root,a.arch,report['source_sha256'],digest_file(cp),runtime,a.device,digest_file(a.reference_checkpoint))
    except (RuntimeError,KeyError,ValueError,OSError,TypeError) as exc:
        report['errors'].append(str(exc))
    atomic_json(root/'scientific_acceptance.json',report)
    return 0 if report['passed'] else 3
if __name__=='__main__':sys.exit(main())
