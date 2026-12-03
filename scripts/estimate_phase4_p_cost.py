#!/usr/bin/env python3
"""Explain P's repeated physical-prefix cost before GPU planning campaigns."""
import argparse
import json
from oran_scheduler.rl.portfolio.p_budget import estimate_p_budget


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actual-ttis',type=int,default=2048)
    p.add_argument('--label-states',type=int,default=128)
    p.add_argument('--iterations',type=int,default=50)
    a=p.parse_args()
    item=estimate_p_budget(actual_ttis=a.actual_ttis,labels=a.label_states,iterations=a.iterations)
    row=item.as_dict()
    row['total_scenario_ttis_all_iterations']=row['total_scenario_ttis']*item.cohort_iterations
    row['physical_scenario_ttis_per_actual_student_tti']=round(
        item.total_scenario_ttis/item.actual_student_ttis,2)
    row['interpretation']=(
        'Analytic lower-bound physical-world TTI replay and lookahead operations '
        'for the current P backend, assuming each root uses independent fresh '
        'physical reconstruction. Excludes rollout initiation, channel setup, '
        'value inference and actual 21-cell per-TTI costs. Not GPU runtime.')
    print(json.dumps(row,indent=2,sort_keys=True))

if __name__=='__main__':main()
