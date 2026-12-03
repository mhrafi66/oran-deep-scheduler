"""Post-decision JSONL physical evidence. This observer has no policy callback."""
from dataclasses import asdict
import json


class GrantTrace:
    def __init__(self, stream):
        self.stream = stream

    def write(self, kind, **data):
        self.stream.write(json.dumps(dict(kind=kind, **data),allow_nan=False)+'\n')

    def decoded(self, cid, tx, outcome, links, retries):
        for pos, link in links.items():
            g = tx.candidate_ues[pos]
            bands = []
            for band, actual in zip(tx.bands,outcome.band_sinrs):
                if pos not in band.candidate_positions:
                    continue
                idx = band.layer_ue_position == band.candidate_positions.index(pos)
                bands.append(dict(rbg=band.rbg_index,
                    group=list(band.physical_ues),layers=int(idx.sum()),
                    predicted_sinr_linear=float(band.predicted_sinr[...,idx].mean()),
                    received_sinr_linear=float(actual[...,idx].mean())))
            self.write('decoded_grant',tti=tx.decision_tti,cell=cid,global_ue=g,
                       candidate=pos,bands=bands,mcs=link.mcs_index,tbler=link.tbler,
                       linked_rbgs=list(link.assigned_rbgs))

    def transition(self, tr, decisions, cells):
        for cid, result in tr.cells.items():
            dec = decisions[cid]
            m = dec.allocation.candidate_by_user_slot.cpu()
            if result.scheduled.scheduled_tb_count or (m>=0).any():
                self.write('executed',tti=tr.physical_tti,cell=cid,
                     requested=[(r,dec.queue_ue_by_candidate[int(pos)]) for r in range(18)
                                 for pos in m[:,r] if pos>=0],
                     scheduled=asdict(result.scheduled),
                     retries=[asdict(x) for x in result.state.retry_reservations])
            # Include the terminal drain boundary, where next_state is None.
            public = result.next_state.packets if result.next_state else cells[cid].world.packet_world._observation
            for e in getattr(public,'arrived_feedback',()):
                self.write('feedback',**asdict(e))
            for e in public.new_public_events:
                self.write('packet_event',cell=cid,event=asdict(e))
            if tr.terminated:
                for row in cells[cid].world.packet_world.records():
                    self.write('original_packet',cell=cid,row=asdict(row))
        self.stream.flush()
