"""Summarize the first observed loss of service along each traced arm's path."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path


def summarize(stream):
    counters=defaultdict(Counter)
    per_ue=defaultdict(lambda:defaultdict(Counter))
    arm='policy'
    for line in stream:
        row=json.loads(line)
        kind=row['kind']
        if kind=='arm':
            arm=row['arm']
            continue
        a=counters[arm]
        if kind=='executed':
            a['requested_ue_rbgs']+=len(row['requested'])
            for k,v in row['scheduled'].items():
                if k!='tti_index':a[k]+=v
        elif kind=='decoded_grant':
            a['linked_ue_rbgs']+=len(row['linked_rbgs'])
            a['linked_grants']+=1
            u=per_ue[arm][f"global-{row['global_ue']}"]
            u['grants']+=1;u['sum_tbler']+=row['tbler'];u['sum_mcs']+=row['mcs']
            for b in row['bands']:
                u['bands']+=1;u['multiuser_bands']+=len(b['group'])>1
                u['sum_predicted_sinr_linear']+=b['predicted_sinr_linear']
                u['sum_received_sinr_linear']+=b['received_sinr_linear']
        elif kind in ('arrived_v2','feedback'):
            a['acks' if row['ack'] else 'nacks']+=1
            a['arrived_retries']+=row['attempt']>1
            a['max_feedback_delay']=max(a['max_feedback_delay'],row['due_tti']-row['sent_tti'])
        elif kind=='packet_event':
            e=row['event']
            if e['kind']=='confirmed_range':a['confirmed_range_bytes']+=e['end']-e['start']
        elif kind=='original_packet':
            p=row['row'];size=p['offer']['size_bytes']
            a['offered_original_bytes']+=size
            ok=p['timely_completion_ack_tti'] is not None
            fail=p['failed_original_tti'] is not None
            if ok==fail:raise ValueError('Original packet lacks unique terminal disposition')
            a['timely_original_bytes']+=size*ok
            a['failed_original_bytes']+=size*fail
            a['failed_partially_confirmed_packets']+=bool(fail and p['confirmed_bytes'])
            a['late_completed_originals']+=p['late_completion_ack_tti'] is not None
    out={}
    for name,a in counters.items():
        if a['requested_ue_rbgs']!=a['linked_ue_rbgs']:
            cut='requested and physically linked UE–RBG counts disagree'
        elif not a['linked_grants']:cut='no linked grants'
        elif not a['scheduled_original_payload_bytes']:cut='grants carried no original payload'
        elif not a['acks']:cut='no arrived successful HARQ attempts'
        elif not a['confirmed_range_bytes']:cut='ACKs without confirmed original ranges'
        elif not a['timely_original_bytes']:cut='confirmed ranges produced no timely complete originals'
        else:cut='timely original completions observed'
        out[name]=dict(counts=dict(a),first_observed_boundary=cut,radio_by_receiver=per_ue[name])
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path)
    with p.parse_args().trace.open() as stream:print(json.dumps(summarize(stream),indent=2))
