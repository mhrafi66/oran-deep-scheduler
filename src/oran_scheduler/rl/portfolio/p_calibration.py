"""Predeclared engineering gate on held-out one-boundary predictions."""
import math
import numpy as np


def summarize(cqi_errors,ack_pairs,missing_pairs,*,expected_cqi=None):
    if any(not math.isfinite(float(v)) for v in cqi_errors):
        raise ValueError('Non-finite CQI forecast')
    def binary(rows):
        if not rows:return None
        a=np.asarray(rows,dtype=float)
        if a.shape!=(len(rows),2) or not np.isfinite(a).all() or ((a[:,0]<0)|(a[:,0]>1)).any() or not np.isin(a[:,1],[0,1]).all():
            raise ValueError('Invalid binary forecast/observation')
        return float(np.mean((a[:,0]-a[:,1])**2))
    brier=binary(ack_pairs)
    mb=binary(missing_pairs)
    pos=[p for p,y in ack_pairs if y]
    neg=[p for p,y in ack_pairs if not y]
    auc=(sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))) if pos and neg else None
    base=len(pos)*len(neg)/len(ack_pairs)**2 if ack_pairs else None
    mae=float(np.mean(np.abs(cqi_errors))) if cqi_errors else None
    if expected_cqi is not None and (type(expected_cqi) is not int or expected_cqi<len(cqi_errors)):
        raise ValueError('CQI target denominator inconsistent')
    coverage=len(cqi_errors)/expected_cqi if expected_cqi else 0.
    passed=(len(cqi_errors)>=36 and coverage>=.9 and min(len(pos),len(neg))>=4 and
            len(missing_pairs)>=4 and mae<=3 and brier<=.22 and brier<base and auc>=.6 and mb<=.20)
    return dict(passed=bool(passed),cqi_n=len(cqi_errors),expected_cqi=expected_cqi,cqi_coverage=coverage,
                cqi_mae=mae,ack_n=len(ack_pairs),ack_positive=len(pos),ack_negative=len(neg),
                ack_auc=auc,ack_brier=brier,ack_constant_brier=base,missing_n=len(missing_pairs),missing_brier=mb)


def evaluate_episodes(rows):
    """Pool independent episodes, retaining each signed forecast and its denominator."""
    seeds=[r['seed'] for r in rows]
    if not rows or len(seeds)!=len(set(seeds)):raise ValueError('Duplicate or empty held-out episodes')
    raw={k:[v for r in rows for v in r[k]] for k in ('cqi_errors','ack_pairs','missing_pairs')}
    expected=sum(r['expected_cqi'] for r in rows)
    summary=summarize(**raw,expected_cqi=expected)
    summary['passed']=summary['passed'] and len(rows)>=2
    return dict(**summary,**raw,heldout_seeds=seeds,episodes=rows)


def verify_calibration(e,config,device,source,runtime):
    from oran_scheduler.utils.event_rng import event_seed
    if (e.get('config')!=config or e.get('device')!=device or e.get('source_sha256')!=source
            or e.get('runtime')!=runtime):
        raise ValueError('Calibration configuration, source or runtime mismatch')
    result=evaluate_episodes(e['episodes'])
    for row in e['episodes']:
        expected=event_seed(config['seed'],'p-calibration-holdout',row['episode'])%(2**31-1)
        if expected!=row['seed']:raise ValueError('Held-out seed provenance mismatch')
    if not result['passed'] or any(result[k]!=e.get(k) for k in result):
        raise ValueError('Held-out report/ACK gate failed or raw evidence differs')
