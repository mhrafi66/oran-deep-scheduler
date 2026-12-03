#!/usr/bin/env python3
"""Compare consumer-visible grant fields (allocation digests + every FrozenTransmitPlan field) before vs after, by case."""
import copyreg, json, sys, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
TREE = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (TREE / 'scripts', TREE / 'src', TREE, Path(__file__).resolve().parent): sys.path.insert(0, str(p))
import torch
import fast_grant as FG
FX = Path(sys.argv[1]); R = Path(sys.argv[2]); TAG = sys.argv[3] if len(sys.argv) > 3 else 'after'
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
slots = {}
for r in inputs: slots.setdefault((r['cohort'], r['tti']), []).append(r)
order = [c for k in sorted(slots) for c in sorted(slots[k], key=lambda z: z['cell'])]
harq = [bool(r['kwargs']['state'].retry_reservations) for r in order]
out = {}
for A in ('X', 'R'):
    b = torch.load(FX / f'plans_{A}_before.pt', weights_only=False); a = torch.load(FX / f'plans_{A}_{TAG}.pt', weights_only=False)
    jb = json.load(open(R / f'A_{A}_before.json')); ja = json.load(open(R / f'A_{A}_{TAG}.json'))
    cases = dict(all=[], busy=[], empty=[], harq_retry=[], missing_csi_public_beam=[])
    fails = []
    for i, (x, y) in enumerate(zip(b, a)):
        e, d, w = FG.plan_equal(x, y)
        busy = type(x).__name__ == 'FrozenTransmitPlan'
        cases['all'].append(e); cases['busy' if busy else 'empty'].append(e)
        if harq[i]: cases['harq_retry'].append(e)
        if busy and x.conservative_candidates: cases['missing_csi_public_beam'].append(e)
        if not e: fails.append((i, w, d))
    out[A] = dict(cells=len(b), allocation_digests_equal=sum(p == q for p, q in zip(jb['digests'], ja['digests'])),
                  plan_fields_bitwise={k: f'{sum(v)}/{len(v)}' for k, v in cases.items()}, failures=fails[:5],
                  fallbacks=dict(before=jb['summary'].get('fallbacks'), after=ja['summary'].get('fallbacks')))
print(json.dumps(out, indent=1)); json.dump(out, open(R / ('A_grant_parity.json' if TAG == 'after' else f'A_grant_parity_{TAG}.json'), 'w'), indent=1)
