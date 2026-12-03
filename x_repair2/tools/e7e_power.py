"""Statistical power of the sign-flip agreement test vs block size, by subsampling the 12 E6 cohort gradients."""
import sys, json, itertools, random
sys.path.insert(0, '/home/claude/x2/work/oran-phase4-integrated/src')
import torch
from oran_scheduler.rl.portfolio.x_evidence_gate import sign_flip_agreement
E7 = sys.argv[1]
out = {}
for f, ests in (('e7_grads.pt', ('native', 'world_time_centered', 'cell_causal', 'ue_causal')), ('e7d_grads.pt', ('cell_immediate',)),
                ('e7b_grads.pt', ('ue_band_causal',))):
    G = torch.load(f'{E7}/{f}', weights_only=False)['grads']
    for est in ests:
        gs = G[est]['all']; res = {}
        for K in (4, 6, 8, 10, 12):
            subs = list(itertools.combinations(range(12), K))
            random.Random(0).shuffle(subs); subs = subs[:200]
            ps = [sign_flip_agreement([gs[i] for i in s])['p_value'] for s in subs]
            res[K] = dict(subsets=len(ps), frac_p_le_005=sum(p <= .05 for p in ps) / len(ps), median_p=sorted(ps)[len(ps) // 2])
        out[est] = res
        print(est, {K: (round(v['frac_p_le_005'], 2), round(v['median_p'], 3)) for K, v in res.items()}, flush=True)
json.dump(out, open(f'{E7}/e7e_power.json', 'w'), indent=1)
