"""Decision-level advantage estimators over a block of K cohorts (scratch; mirrors e7_analyze).

Block statistics use leave-one-out (LOO) baselines across the block's cohorts at the same (TTI, cell[, UE]); training
cohorts share the layout, so the baseline holds channel realization and time-to-go fixed while arrivals, decoding and
policy samples differ.
"""
import torch
import xcredit as XC

ESTIMATORS = ('native', 'cell_immediate', 'ue_immediate', 'ue_band_causal', 'ue_causal')


def loo(x):
    K = x.shape[0]
    return x - (x.sum(0, keepdim=True) - x) / (K - 1)


def shift(x, s):
    out = torch.zeros_like(x)
    if s < x.shape[1]:
        out[:, :x.shape[1] - s] = x[:, s:]
    return out


class Block:
    def __init__(self, cohorts, lag=1, native=None):
        """cohorts: list of dicts with extras, prices (as saved by e6_collect). native: list of {(t,c,j): adv} or None."""
        A = 2
        D, Du = [], []
        for d in cohorts:
            Dk, Ek, Duk = XC.lagrangian_parts(d['extras'], d['prices'], A)
            D.append(Dk); Du.append(Duk)
        self.K = len(cohorts)
        D = torch.stack(D); Du = torch.stack(Du)
        self.Cd = loo(shift(torch.stack([XC.to_go(D[k]) for k in range(self.K)]), lag))
        self.Ud = loo(shift(torch.stack([XC.to_go(Du[k]) for k in range(self.K)]), lag))
        self.Im = loo(shift(D, lag))
        self.Iu = loo(shift(Du, lag))
        self.inc = [d['extras']['incidence'] for d in cohorts]
        self.native = native

    def band_users(self, k, t, c):
        inc = self.inc[k]
        return {b: [u for u in range(40) if bool(inc[t, c, b, u])] for b in range(18)}

    def adv(self, name, k, t, c, dec, j, users):
        kind, ue = dec[0], dec[-1]
        if name == 'native':
            return self.native[k].get((t, c, j), 0.)
        if name == 'cell_immediate':
            return float(self.Im[k, t, c])
        if name in ('ue_causal', 'ue_immediate'):
            src = self.Ud if name == 'ue_causal' else self.Iu
            cell = self.Cd if name == 'ue_causal' else self.Im
            if kind == 'band':
                us = users[dec[2]]
                return float(sum(src[k, t, c, u] for u in us)) if us else 0.
            return float(src[k, t, c, ue]) if ue >= 0 else float(cell[k, t, c])
        if name == 'ue_band_causal':
            if kind == 'band':
                return float(self.Ud[k, t, c, ue]) if ue >= 0 else float(sum(self.Ud[k, t, c, u] for u in users[dec[2]]))
            return float(self.Ud[k, t, c, ue]) if ue >= 0 else float(self.Cd[k, t, c])
        raise KeyError(name)
