"""Max-rate, written out by hand: shows how to fill the allocation matrix yourself.

On every RBG not already taken by a HARQ retransmission, it gives the RBG to the shortlisted UE
with the best reported rate there. Single-user (one UE per RBG), no fairness, so cell-edge UEs
starve: a useful lower bound on fairness and upper bound on cell throughput.

The answer is ``(shortlist, matrix)``: ``matrix`` is [8, 18], row = user slot, column = RBG,
entry = local UE index or -1. Start from ``view.retry_matrix`` so retransmissions stay where they are.
"""
import torch

from oran_scheduler.schedulers.plugin import SHORTLIST_SIZE, CellView


class MaxRateScheduler:
    def schedule(self, view: CellView):
        matrix = view.retry_matrix.clone()
        retrying = list(view.retransmitting)

        # Shortlist: retransmissions first, then the UEs with data and the best average reported rate.
        mean_rate = (view.rates * view.csi_valid).sum(dim=1)
        ready = [ue for ue in range(view.num_ues)
                 if ue not in retrying and view.can_take_new_data[ue] and view.queued_bytes(ue) > 0]
        ready.sort(key=lambda ue: -float(mean_rate[ue]))
        shortlist = tuple(retrying + ready)[:SHORTLIST_SIZE]
        new_data = [ue for ue in shortlist if ue not in retrying]
        if not new_data:
            return shortlist, matrix

        rates = view.rates[new_data]                        # [candidates, 18]
        best = rates.argmax(dim=0)                          # best candidate on each RBG
        for rbg in range(matrix.shape[1]):
            if (matrix[:, rbg] >= 0).any():                 # a retransmission holds this RBG
                continue
            if float(rates[best[rbg], rbg]) <= 0:           # nobody can use it
                continue
            matrix[0, rbg] = new_data[int(best[rbg])]
        return shortlist, matrix
