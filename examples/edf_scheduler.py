"""Earliest-deadline-first: the smallest useful custom scheduler.

Each slot it ranks the UEs by the deadline of their most urgent queued packet (UEs without a
deadline packet go last, in proportional-fair order) and lets ``su_allocation`` hand out the RBGs
to that shortlist. Run it with

    python scripts/run_sim.py configs/my_scheduler.toml
"""
from oran_scheduler.schedulers.plugin import CellView, su_allocation

NO_DEADLINE = 10**9


class EDFScheduler:
    def schedule(self, view: CellView):
        pf_position = {ue: i for i, ue in enumerate(view.pf_ranking)}
        candidates = [ue for ue in range(view.num_ues) if view.can_take_new_data[ue] and view.queued_bytes(ue) > 0]

        def urgency(ue):
            deadline = view.earliest_deadline(ue)
            return (NO_DEADLINE if deadline is None else deadline, pf_position.get(ue, view.num_ues))

        return su_allocation(view, sorted(candidates, key=urgency))
