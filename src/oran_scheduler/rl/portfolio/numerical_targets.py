"""Detached FP64 physical GAE kernel, usable without the neural runtime."""
import numpy as np


def physical_component_gae(feedback,values,*,trace_lambda=.95,terminal=True):
    feedback=np.asarray(feedback,dtype=np.float64)
    values=np.asarray(values,dtype=np.float64)
    if feedback.ndim<1 or len(feedback)<1 or values.shape!=(len(feedback)+1,*feedback.shape[1:]):
        raise ValueError('Values must include the following-boundary bootstrap')
    if not np.isfinite(feedback).all() or not np.isfinite(values).all():
        raise ValueError('Nonfinite physical data')
    if not np.isfinite(trace_lambda) or not 0<=trace_lambda<=1 or type(terminal) is not bool:
        raise ValueError('Invalid physical GAE parameters')
    if terminal and np.any(values[-1]!=0):
        raise ValueError('Only a closed terminal has zero bootstrap')
    advantage=np.empty_like(feedback);running=np.zeros(feedback.shape[1:])
    for t in range(len(feedback)-1,-1,-1):
        running=feedback[t]+values[t+1]-values[t]+trace_lambda*running
        advantage[t]=running
    return advantage,advantage+values[:-1]
