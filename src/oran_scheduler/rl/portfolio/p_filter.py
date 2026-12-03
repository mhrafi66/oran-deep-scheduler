"""Public observation likelihoods and sequential importance resampling (P.6)."""
import math
import numpy as np


class ParticleWeights:
    def __init__(self, seeds):
        self.ids = np.asarray(seeds,dtype=np.int64)
        if self.ids.shape!=(128,) or len(np.unique(self.ids))!=128:
            raise ValueError('Exactly 128 distinct independent prior seeds required')
        self.logw = np.full(128,-math.log(128))
        self.diagnostics = []

    def update(self, likelihood, rng, tti):
        increment = np.asarray(likelihood,dtype=float)
        if increment.shape!=(128,) or not np.isfinite(increment).all():
            raise ValueError('Invalid public likelihood vector')
        raw = self.logw + increment
        raw -= np.max(raw)
        w = np.exp(raw)
        w /= w.sum()
        ess = float(1/(w@w))
        ancestry = np.arange(128)
        if ess < 64:
            cumulative = np.cumsum(w)
            cumulative[-1] = 1
            ancestry = np.searchsorted(cumulative,(rng.random()+np.arange(128))/128,side='right')
            self.ids = self.ids[ancestry]
            self.logw.fill(-math.log(128))
        else:
            self.logw = np.log(np.maximum(w,np.finfo(float).tiny))
        self.diagnostics.append(dict(tti=int(tti),ess=ess,ancestors=int(len(np.unique(self.ids))),
                                     resampled=bool(ess<64)))
        return ancestry


def report_log_likelihood(cqi, predicted_cqi, rank, predicted_rank, chord2):
    errors = np.abs(np.asarray(cqi,dtype=float)-np.asarray(predicted_cqi,dtype=float))
    distance = np.asarray(chord2,dtype=float)
    if not np.isfinite(distance).all() or np.any(distance<0):
        raise ValueError('Invalid reported-subspace distance')
    floor = math.log(1e-8)
    return float(np.maximum(-errors,floor).sum()+np.maximum(-distance/.1,floor).sum()
                 +math.log(.1)*np.count_nonzero(np.asarray(rank)!=np.asarray(predicted_rank)))


def feedback_log_likelihood(tbler, ack):
    if type(ack) is not bool or not 0 <= tbler <= 1:
        raise ValueError('Invalid arrived TB observation')
    return math.log(max(1e-8,1-tbler if ack else tbler))
