"""Independent synchronous cohorts on the streamed common Sionna/NR PHY."""
from dataclasses import replace
import torch
from oran_scheduler.utils.physical_rng import isolated_channel_rng, policy_generator, sionna_device
from oran_scheduler.utils.event_rng import event_seed
from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
from oran_scheduler.rl.phase6_r_reported_pf import PublicACKPFHistory, reported_su_pf_allocation
from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report
from oran_scheduler.simulator.phase4_coupled_phy import BackgroundCell, SilentCell
from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld,LocalCell
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld, HandoverTransfer, harq_new_data_blocked
from oran_scheduler.schedulers.reported_mu_sds import reported_sds, score_reported_sets
from oran_scheduler.schedulers.one_lds_temporal import (NUM_CANDIDATES, SE_MAX_BITS_PER_RE, one_lds_schedule,
                                                        precoder_cross_correlation, static_candidate_features)
from oran_scheduler.simulator.phase4_handover import A3Trigger, TTI_MS
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival
from oran_scheduler.simulator.phase4_training_world import Phase4CohortConfig,Phase4TrainingWorld
from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity, OuterLoopLA
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
from oran_scheduler.simulator.service_aware_nr_grants import NRGrantAssembler,PDSCHDataRegion
from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec
from .world_policy import act_portfolio_world
from .physical_trajectory import PortfolioRecordedDecision, PortfolioPhysicalTrajectoryCollector,PREFIX_COUNTS
from .network_models import capture_public_frame
from .physical_returns import completed_cohort_targets,assert_original_packet_reward_reconciles


class TemporalWorld:
    def __init__(self, protocol, *, layout_seed, cohort_seed, prices, version, device, public_prefix=None,
                 channel_seed=None, fidelity=None, radio_options=None, pf_buffer_aware=False, mu_max_ues=4):
        """``fidelity`` selects the link-level fixes (default: legacy behaviour).

        ``radio_options`` are passed to :class:`TemporalRadio` (e.g.
        ``channel_batching='cell'`` for the fast batched channel mode).
        ``pf_buffer_aware`` makes the PF baseline allocate only the RBGs a
        UE's queue needs (see ``reported_su_pf_allocation``).
        ``mu_max_ues`` caps the UEs per RBG of the MU-MIMO comparators
        ('MU_BASELINE', 'MU_PF_GREEDY'); 4 is the anchor paper's setting for
        this 18-PRB band.
        """
        self.pf_buffer_aware = pf_buffer_aware
        if not 1 <= mu_max_ues <= 8:
            raise ValueError('mu_max_ues must be between 1 and 8')
        self.mu_max_ues = mu_max_ues
        self._transmit_report = None
        p = self.p = protocol
        self.fidelity = RadioFidelity() if fidelity is None else fidelity
        device = sionna_device(device)
        self.seed, self.device = cohort_seed, device
        self.hypothetical = public_prefix is not None
        self.price_identity = (version, prices.detach().cpu().double().tolist())
        # Handover: every cell gets 40 UE slots (UEs come and go); slot s has
        # the traffic kind of local UE s % users. Without handover the slots
        # are exactly the protocol's UEs, as before.
        self.handover = self.fidelity.handover
        self.slots = 40 if self.handover else p.users
        kind = lambda s: s % p.users
        self.arrivals = self._routed_arrivals if self.handover else (lambda t: p.arrivals(cohort_seed, t))
        self.radio = TemporalRadio(p, layout_seed, device, channel_seed=channel_seed, fidelity=self.fidelity,
                                   **(radio_options or {}))
        if public_prefix is not None:
            self.radio.public_override = public_prefix.reports
        self.pf = [PublicACKPFHistory(self.slots) for _ in range(p.active_cells)]
        la = LinkAdaptationConfig(device=device)
        clock = Phase4CohortConfig(p.injection,p.deadline,p.ack_delay)
        cells = {}
        users = tuple(range(self.slots))
        self._maps = {}
        for c in range(21):
            active = c < p.active_cells
            flows = [QoSFlowSpec(u,'service',p.five_qi_for(kind(u)),10,pdb_ttis=p.deadline_for(kind(u)),
                                 max_queue_bytes=p.max_queue_for(kind(u)))
                     for u in users]
            packet = Phase4PacketWorld(num_ues=40,flows=flows,origin_cell_id=c,
                         seed=cohort_seed+c,feedback_delay_ttis=p.ack_delay,max_transmissions=3,
                         harq_processes=p.harq_processes,
                         rlc_segmentation=p.rlc_segmentation)
            region = PDSCHDataRegion() if self.fidelity.data_re_per_prb == 156 else PDSCHDataRegion(
                num_pdsch_symbols=13, dmrs_re_per_prb={144: 12, 132: 24}[self.fidelity.data_re_per_prb])
            grants = NRGrantAssembler(bandwidth=self.radio.geometry.bandwidth,region=region,
                                      channel_num_prbs=p.prbs)
            def reject(*args):
                raise RuntimeError('Links must be supplied by the coupled decoder')
            # Even silent cells retain the configured zero-demand flow identities.
            # The feature builder must admit every UE whose flow exists; an
            # inactive cell remains silent and receives no packet arrivals.
            # The mapping dict is shared with LocalCell and changed in place at handovers.
            self._maps[c] = {u: c*p.users+u for u in range(p.users)} if active else {}
            features = ((lambda obs, c=c: self.radio.public_features(c, obs, self._maps[c])) if self.handover
                        else (lambda obs, c=c: self.radio.public_features(c, obs)))
            world = Phase4TrainingWorld(packet_world=packet,grants=grants,
                class_by_flow={(u,'service'):p.class_for(kind(u)) for u in users},link_provider=reject,
                radio_provider=features if active else None,
                admitted_ues=users,config=clock,require_radio_for_step=False)
            world.dual.initialize_frozen([prices[c].tolist()],version=version)
            cells[c] = LocalCell(world,self._maps[c],la)
        self.net = Phase4JointWorld(cells, align_grant_re=True,
            link_rng=lambda cell, t: isolated_channel_rng(device,
                event_seed(cohort_seed, 'link-abstraction', cell, t) % (2**31-1)))
        if self.fidelity.olla:
            self.net.olla = OuterLoopLA(self.fidelity)
        self.net.harq_chase_combining = self.fidelity.harq_chase_combining
        if not self.fidelity.is_legacy:
            # Same physics, one batched sum over neighbours instead of a Python
            # loop (equal to round-off; legacy keeps the loop for bitwise replay).
            self.net.decoder_options = {'vectorized_interference': True}
        if self.fidelity.interference_aware_csi and self.fidelity.interference_measurement == 'scheduled':
            self.net.transmission_observer = self.radio.record_transmissions
        self.net.reset(initial_arrivals=(p.arrivals(cohort_seed,0) if public_prefix is None else public_prefix.initial_arrivals))
        if self.handover:
            self._init_handover()

    # ----- handover (fidelity.handover) ---------------------------------------------
    def _init_handover(self):
        p, f = self.p, self.fidelity
        count = p.active_cells * p.users
        # Ledger owner (cell, slot) of every UE: the source cell until the target admits it.
        self.owner = [(g // p.users, g % p.users) for g in range(count)]
        self.busy = {c: set(self._maps[c]) for c in range(p.active_cells)}
        self.slot_history = {(c, s): [(0, g)] for c in range(p.active_cells) for s, g in self._maps[c].items()}
        self.in_transit = {}
        self._just_triggered = []
        self.handover_log = []
        self.handover_postponed = 0
        self.interruption_ttis = max(1, round(f.handover_interruption_ms / TTI_MS))
        self.a3 = A3Trigger(count, p.active_cells, f.handover_hysteresis_db, f.handover_ttt_ms)

    def _kind(self, slot):
        p = self.p
        k = slot % p.users
        return (p.class_for(k), p.five_qi_for(k), p.deadline_for(k), p.max_queue_for(k))

    def owner_at(self, cell, slot, tti):
        """Global UE that held ``slot`` of ``cell`` at ``tti`` (None if free)."""
        if not self.handover:
            return cell * self.p.users + slot if slot < self.p.users else None
        g = None
        for start, who in self.slot_history.get((cell, slot), ()):
            if start > tti:
                break
            g = who
        return g

    def _routed_arrivals(self, t):
        """Packet arrivals of TTI ``t`` per cell, by the UE slot that owns each UE's queue at ``t``."""
        p = self.p
        out = {}
        for c, offers in p.arrivals(self.seed, t).items():
            for e in offers:
                g = c * p.users + e.ue_index
                h = self.in_transit.get(g)
                cell, slot = h['target'] if h is not None and t >= h['import_tti'] else self.owner[g]
                out.setdefault(cell, []).append(FlowPacketArrival(slot, e.flow_id, e.size_bytes))
        return {c: tuple(v) for c, v in out.items()}

    def _handover_decisions(self, t):
        """A3 check after the decisions of TTI ``t``; triggered UEs detach at ``t + 1``."""
        r = self.radio
        if r.rsrp_db is None:
            return
        count = len(self.owner)
        eligible = torch.tensor([g not in self.in_transit for g in range(count)])
        for g, target in self.a3.step(t, r.rsrp_db, torch.tensor(r.serving), eligible):
            source, slot = self.owner[g]
            want = self._kind(g % self.p.users)
            free = [s for s in range(40) if s not in self.busy[target] and self._kind(s) == want]
            if not free:
                self.handover_postponed += 1
                continue
            new = free[0]
            imp = t + 1 + self.interruption_ttis
            transfer = HandoverTransfer(imp)
            self.net.cells[source].world.packet_world.handover_out(slot, transfer)
            self.net.cells[target].world.packet_world.handover_in(new, transfer)
            self.busy[target].add(new)
            r.set_serving(g, target, imp)
            self.a3.reset_ue(g)
            h = dict(ue=g, trigger_tti=t, import_tti=imp, source=(source, slot), target=(target, new),
                     transfer=transfer)
            self.in_transit[g] = h
            self._just_triggered.append(h)

    def _handover_commit(self, T):
        """Bookkeeping after the packet worlds began TTI ``T`` (detach / attach UEs)."""
        olla = self.net.olla
        for h in self._just_triggered:
            # The source forwarded the queue at T: it no longer schedules the UE.
            c, s = h['source']
            del self._maps[c][s]
            self.slot_history[(c, s)].append((T, None))
            self.pf[c].averages[s] = self.pf[c].floor
            if olla is not None:
                olla.forget(c, s)
        self._just_triggered = []
        for g, h in tuple(self.in_transit.items()):
            if T != h['import_tti']:
                continue
            (c0, s0), (c, s) = h['source'], h['target']
            self._maps[c][s] = g
            self.owner[g] = (c, s)
            self.busy[c0].discard(s0)
            self.slot_history.setdefault((c, s), []).append((T, g))
            self.pf[c].averages[s] = self.pf[c].floor
            if olla is not None:
                olla.forget(c, s)
            self.handover_log.append(dict(ue=g, trigger_tti=h['trigger_tti'], import_tti=T,
                                          source=list(h['source']), target=list(h['target']),
                                          forwarded_packets=len(h['transfer'].packets)))
            del self.in_transit[g]

    def interference_kwargs(self):
        """Measured-interference argument for transmit planning, if enabled."""
        i = self.radio.interference
        return {} if i is None else {'reported_interference_w': i}

    def transmit_report(self):
        """The CSI report as the gNB uses it to transmit this TTI.

        Same as the published report, except that with
        ``rank_adaptation='cqi_olla'`` each UE's rank is the OLLA-adjusted
        rank (see ``TemporalRadio.transmit_rank``). Cached per TTI.
        """
        return self._gnb_view()[0]

    def scheduler_rates(self):
        """Per-(UE, RBG) rates the scheduler ranks and sizes grants with, [all UEs, 18].

        The published CQI rates, or with ``olla_scheduler_rates`` the
        OLLA-corrected rates at the transmitted rank. Cached per TTI.
        """
        return self._gnb_view()[1]

    def olla_backoff(self):
        """OLLA back-off of every UE in dB (its serving cell's entry), [all UEs]; zeros without OLLA."""
        r, olla = self.radio, self.net.olla
        if olla is None:
            return [0.0] * r.count
        if self.handover:
            return olla.offsets_at([None if g in self.in_transit else self.owner[g] for g in range(r.count)])
        return olla.offsets(r.count // self.p.users, self.p.users)

    def _mu_sds(self, arch, c, state, rates, shortlist, first_layer, history=None):
        """Spatial-domain step of the MU-MIMO comparators: co-schedule more UEs on the SU-PF RBGs.

        ``first_layer`` is the [8, 18] local-UE matrix of the buffer-aware SU-PF. Returns the same
        matrix with UEs added per RBG by ``reported_sds`` ('MU_BASELINE' = first improvement,
        'MU_PF_GREEDY' = best PF sum metric), scored from the transmit report only.
        """
        r = self.radio
        report = self.transmit_report()
        mapping = self.net.cells[c].global_ue_by_local
        rank_all = report.recommended_rank[0]
        public = state.packets
        retry = {int(res.ue_index) for res in state.retry_reservations}
        first = [int(u) for u in first_layer[0].tolist() if u >= 0]
        local = sorted(set(shortlist) | set(first))
        lookup = torch.full((self.slots,), -1, dtype=torch.long, device=self.device)
        lookup[local] = torch.tensor([mapping[u] for u in local], device=self.device)
        edge = state.tensors.edge_valid[:self.slots].to(self.device)
        eligible = state.tensors.eligible
        ok = {u: bool(eligible[u]) and u not in retry and not harq_new_data_blocked(public, u) for u in shortlist}
        data_re = rates.new_tensor([(b - a) * self.fidelity.data_re_per_prb / 12 for a, b in r.geometry.sc_spans])
        need = {u: float('inf') for u in shortlist}
        if self.pf_buffer_aware:
            unsent = {u: 0 for u in shortlist}
            for flow in public.flows:
                if flow.ue_index in unsent:
                    unsent[flow.ue_index] += int(flow.eligible_unsent_bytes)
            need = {u: 8 * unsent[u] * 1.25 for u in shortlist}   # same headroom as the SU-PF
        growable = torch.tensor([int(first_layer[0, b]) >= 0 and int(first_layer[0, b]) not in retry
                                 and bool(edge[int(first_layer[0, b]), b]) for b in range(18)])
        hist = self.pf[c] if history is None else history
        backoff = torch.as_tensor(self.olla_backoff(), dtype=torch.float32, device=self.device)
        snap, eff = report.csi_snapshot[0], report.effective_channels[0]

        def score(ues, rbgs):
            physical = torch.where(ues >= 0, lookup[ues.clamp_min(0)], -1)
            return score_reported_sets(snapshot=snap, effective=eff, rank=rank_all,
                                       interference=r.interference, backoff_db=backoff, power=r.power,
                                       noise=r.noise, data_re=data_re, ues=physical, rbgs=rbgs)

        return reported_sds(mode='baseline' if arch in ('MU_BASELINE', 'MU_MLWDF') else 'pf_greedy', first_layer=first_layer,
                            candidates=list(shortlist), candidate_ok=ok, edge_ok=edge, growable=growable,
                            rank={u: int(rank_all[mapping[u]]) for u in local},
                            average={u: max(hist.floor, hist.averages[u]) for u in local},
                            need_bits=need, score=score, max_ues=self.mu_max_ues)

    def _lds_allocations(self, policy):
        """1LDS or 2LDS (``policy.design``) for every active cell at once: {cell: (shortlist, [8, 18] local-UE matrix)}.

        Same pipeline position as the MU comparators: the PF shortlist (retries first), HARQ
        retransmissions on their reserved RBGs, then the 1LDS layer loop (``one_lds_schedule``) on the
        other RBGs, with ``mu_max_ues`` layers. Estimates use the transmit report only. ``policy`` is a
        ``OneLDSPolicy``; its ``last`` attribute receives the layer records and each cell's geometric
        mean PF average (bytes/TTI, for the PPO reward).
        """
        from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
        r, dev, k_n = self.radio, self.device, NUM_CANDIDATES
        report = self.transmit_report()
        rank_all = report.recommended_rank[0]
        snap, eff = report.csi_snapshot[0], report.effective_channels[0]
        backoff = torch.as_tensor(self.olla_backoff(), dtype=torch.float32, device=dev)
        data_re = torch.tensor([(b - a) * self.fidelity.data_re_per_prb / 12 for a, b in r.geometry.sc_spans],
                               device=dev)
        n_cells = self.p.active_cells
        phys = torch.full((n_cells, k_n), -1, dtype=torch.long, device=dev)
        ok = torch.zeros(n_cells, k_n, dtype=torch.bool, device=dev)
        edge = torch.zeros(n_cells, k_n, 18, dtype=torch.bool, device=dev)
        reserved = torch.zeros(n_cells, 18, dtype=torch.bool, device=dev)
        need = torch.full((n_cells, k_n), float('inf'), device=dev)
        unsent_bits = torch.zeros(n_cells, k_n, device=dev)
        avg = torch.ones(n_cells, k_n, device=dev)
        rates_k = torch.zeros(n_cells, k_n, 18, device=dev)
        geomean = torch.ones(n_cells, device=dev)
        lists, retry_mats = [], []
        for c in range(n_cells):
            state, rates, ids = self.policy_inputs(c)
            mapping = self.net.cells[c].global_ue_by_local
            hist = self.pf[c]
            shortlist = list(shortlist_with_required_retries(state, ids))
            if len(shortlist) > k_n:
                raise RuntimeError('PF shortlist longer than the 1LDS candidate slots')
            public = state.packets
            retry_mat = reported_su_pf_allocation(
                public=public, eligible=torch.zeros(self.slots, dtype=torch.bool, device=dev),
                reported_scores=rates, history=hist, retry_reservations=state.retry_reservations)
            reserved[c] = (retry_mat >= 0).any(0)
            retry = {int(res.ue_index) for res in state.retry_reservations}
            if getattr(public, 'harq_processes', 1) == 1:      # same rule as the SU-PF
                blocked = {int(h.ue_index) for h in public.harq}
            else:
                blocked = {int(h.ue_index) for h in public.harq if harq_new_data_blocked(public, int(h.ue_index))}
            unsent = {u: 0 for u in shortlist}
            for flow in public.flows:
                if flow.ue_index in unsent:
                    unsent[flow.ue_index] += int(flow.eligible_unsent_bytes)
            n = len(shortlist)
            if n:
                sl = torch.tensor(shortlist, device=dev)
                phys[c, :n] = torch.tensor([mapping[u] for u in shortlist], device=dev)
                ok[c, :n] = torch.tensor([bool(state.tensors.eligible[u]) and u not in retry and u not in blocked
                                          for u in shortlist], device=dev)
                edge[c, :n] = state.tensors.edge_valid[sl.cpu()].to(dev)
                bits = torch.tensor([8.0 * unsent[u] for u in shortlist], device=dev)
                unsent_bits[c, :n] = bits
                if self.pf_buffer_aware:
                    need[c, :n] = bits * 1.25                # same headroom as the SU-PF
                avg[c, :n] = torch.tensor([max(hist.floor, hist.averages[u]) for u in shortlist], device=dev)
                rates_k[c, :n] = rates[sl]
            current = [max(hist.floor, hist.averages[u]) for u in mapping]
            if current:
                geomean[c] = torch.tensor(current, dtype=torch.float64).log().mean().exp().item()
            lists.append(shortlist)
            retry_mats.append(retry_mat)
        valid = phys >= 0
        rank_k = torch.where(valid, rank_all[phys.clamp_min(0)].long(), 0)
        kappa = precoder_cross_correlation(eff[phys.clamp_min(0)], rank_k)
        static, subband = static_candidate_features(
            average=avg, rank=rank_k, unsent_bits=unsent_bits, rates=rates_k, valid=valid,
            buffer_norm_bits=policy.buffer_norm_bits or float(data_re.sum()) * SE_MAX_BITS_PER_RE)

        def score(ues, cells, rbgs):
            physical = torch.where(ues >= 0, phys[cells[:, None], ues.clamp_min(0)], -1)
            return score_reported_sets(snapshot=snap, effective=eff, rank=rank_all, interference=r.interference,
                                       backoff_db=backoff, power=r.power, noise=r.noise, data_re=data_re,
                                       ues=physical, rbgs=rbgs)

        common = dict(static=static, subband=subband, kappa=kappa, valid=valid, candidate_ok=ok, edge_ok=edge,
                      reserved=reserved, need_bits=need, average=avg, score=score, policy=policy.act,
                      layers=self.mu_max_ues)
        if getattr(policy, 'design', '1LDS') == '2LDS':
            from oran_scheduler.schedulers.two_lds_temporal import two_lds_schedule
            result = two_lds_schedule(**common)
        else:
            result = one_lds_schedule(**common, with_expert=policy.with_expert,
                                      follow_expert=getattr(policy, 'follow_expert', False))
        policy.last = dict(result=result, geomean_bytes_per_tti=geomean, valid=valid)
        out = {}
        for c in range(n_cells):
            matrix = retry_mats[c].clone()
            if lists[c]:
                sl = torch.tensor(lists[c], device=dev)
                mem = result.members[c]                                            # [18, layers]
                local = torch.where(mem >= 0, sl[mem.clamp_min(0)], -1)
                free = ~reserved[c]
                matrix[:local.shape[1], free] = local[free].T
            out[c] = (tuple(lists[c]), matrix)
        return out

    def _gnb_view(self):
        r, olla = self.radio, self.net.olla
        rank_on = self.fidelity.rank_adaptation == 'cqi_olla'
        if olla is None or not (rank_on or self.fidelity.olla_scheduler_rates):
            return r.report, r.rates
        t = self.net.states[0].tti_index
        if self._transmit_report is None or self._transmit_report[0] != t:
            backoff = self.olla_backoff()
            rank = r.transmit_rank(backoff)
            report = replace(r.report, recommended_rank=rank) if rank_on else r.report
            rates = r.transmit_rates(rank, backoff) if self.fidelity.olla_scheduler_rates else r.rates
            self._transmit_report = (t, report, rates)
        return self._transmit_report[1:]

    def policy_inputs(self,c):
        """One common causal SU-PF ranking for every externally shortlisted policy."""
        state = self.net.states[c]
        hist = self.pf[c]
        if hist.last_tti != state.tti_index:
            hist.accept(state.packets)
        if self.handover:
            every, mapping = self.scheduler_rates(), self._maps[c]
            rates = every.new_zeros(self.slots, every.shape[1])
            if mapping:
                rates[list(mapping)] = every[list(mapping.values())]
        else:
            rates = self.scheduler_rates()[c*self.p.users:(c+1)*self.p.users]
        score = rates.mean(dim=1).cpu().tolist()
        ids = sorted((u for u in range(self.slots) if state.tensors.eligible[u]),
                     key=lambda u:(-score[u]/max(hist.floor,hist.averages[u]),u))
        return state, rates, ids

    def policy_step(self, arch, actor, *, greedy, record=True, forced_actions=None, recorder=None, policy_seed=None):
        r = self.radio
        t = self.net.states[0].tti_index
        decisions,txs,counts,records = {},{},{},{}
        lds = self._lds_allocations(actor) if arch in ('LDS1', 'LDS2') else None
        for c in range(21):
            matrix = torch.full((8,18),-1,device=self.device,dtype=torch.long)
            dec = DownlinkSchedulingDecision(CellAllocation(matrix),(),None)
            tx = (BackgroundCell(c,t,r.power) if c >= self.p.active_cells and self.fidelity.background_load
                  else SilentCell(c,t))
            if c < self.p.active_cells:
                state,rates,ids = self.policy_inputs(c)
                mapping = self.net.cells[c].global_ue_by_local
                if arch in ('PF','MU_BASELINE','MU_PF_GREEDY','MU_MLWDF','LDS1','LDS2'):
                    if arch in ('LDS1','LDS2'):
                        shortlist, matrix = lds[c]
                    else:
                        from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
                        hist = self.pf[c]
                        if arch == 'MU_MLWDF':
                            # M-LWDF: the MU Baseline pipeline ranked by a_i W_i r_i / R_i (schedulers/mlwdf.py).
                            from oran_scheduler.schedulers.mlwdf import mlwdf_weights, weighted_history
                            weights = mlwdf_weights(state.packets, t, lambda u: self.p.flow_type(u % self.p.users),
                                                    self.slots)
                            hist = weighted_history(hist, weights)
                            score = rates.mean(dim=1).cpu().tolist()
                            ids = sorted(ids, key=lambda u: (-score[u] / hist.averages[u], u))
                        shortlist=shortlist_with_required_retries(state,ids)
                        allowed=torch.zeros(self.slots,dtype=torch.bool,device=self.device)
                        if shortlist:allowed[list(shortlist)]=True
                        matrix = reported_su_pf_allocation(public=state.packets,
                           eligible=allowed & state.tensors.eligible[:self.slots].to(self.device),
                           reported_scores=rates,history=hist,retry_reservations=state.retry_reservations,
                           **({'data_re_per_rbg': rates.new_tensor([(b-a)*self.fidelity.data_re_per_prb/12
                                                                     for a,b in r.geometry.sc_spans])}
                              if self.pf_buffer_aware else {}))
                        if arch in ('MU_BASELINE','MU_PF_GREEDY','MU_MLWDF'):
                            matrix = self._mu_sds(arch, c, state, rates, shortlist, matrix, history=hist)
                    physical_matrix=matrix
                    positions=torch.full((self.slots+1,),-1,dtype=torch.long,device=self.device)
                    for j,u in enumerate(shortlist):positions[u]=j
                    matrix=positions[physical_matrix]
                    dec = DownlinkSchedulingDecision(CellAllocation(matrix),shortlist,None)
                    if bool((matrix>=0).any()):
                        rank = self.transmit_report().recommended_rank.clone()
                        for res in state.retry_reservations:
                            rank[0,mapping[res.ue_index]] = res.num_layers
                        missing = frozenset((mapping[int(u)],band) for band in range(18)
                            for u in physical_matrix[:,band].tolist() if u>=0 and not state.tensors.edge_valid[u,band])
                        tx = freeze_transmitter_from_report(allocation=dec.allocation,
                           candidate_ues=torch.tensor([mapping[u] for u in shortlist],device=self.device),
                           reported_csi=replace(r.report,recommended_rank=rank),report_tti=state.tensors.report_tti,
                           decision_tti=t,subcarriers_per_rbg=r.geometry.nominal_sc_per_rbg,
                           rbg_subcarrier_spans=r.geometry.sc_spans,serving_cell_index=c,
                           tx_power_w=r.power,noise_power_w=r.noise,missing_edges=missing,
                           **self.interference_kwargs())
                else:
                    extra = {}
                    if arch=='X':
                        full = rates.new_zeros(40,18)
                        full[:rates.shape[0]] = rates
                        extra.update(x_rates=full,x_rate_source='published:temporal-uma-noisy-svd-cqi4',
                                     x_data_re_per_rbg=rates.new_tensor([(b-a)*self.fidelity.data_re_per_prb/12
                                                                         for a,b in r.geometry.sc_spans]))
                    if forced_actions and c in forced_actions:
                        extra['conditional_actions'] = forced_actions[c]
                    step = act_portfolio_world(architecture=arch,actor=actor,state=state,
                         reported_csi=self.transmit_report(),local_to_global=mapping,serving_cell_index=c,
                         tx_power_w=r.power,noise_power_w=r.noise,subcarriers_per_rbg=r.geometry.nominal_sc_per_rbg,
                         rbg_subcarrier_spans=r.geometry.sc_spans,shortlist=() if arch=='T' else ids,
                         **self.interference_kwargs(),
                         greedy=greedy, generator=policy_generator(
                             self.seed if policy_seed is None else policy_seed, arch, c, t, self.device), **extra)
                    dec,tx = step.physical_action.physical.decision,step.physical_action.physical.transmission
                    counts[c] = PREFIX_COUNTS[arch]
                    if record:
                        records[c] = PortfolioRecordedDecision.capture(state=state,step=step)
            decisions[c],txs[c] = dec,tx
        if self.handover:
            self._handover_decisions(t)
        arrivals = self.arrivals(t+1)
        if recorder is not None:
            recorder.capture_start(self)
        self.net.public_grant_observer=recorder.record_headers if recorder is not None else None
        try:
            tr = self.net.step(decisions=decisions,transmissions=txs,current_h_freq=r.frame(t),
                               next_arrivals=arrivals,prefix_counts=counts)
        finally:
            self.net.public_grant_observer=None
        if self.handover:
            self._handover_commit(t+1)
        if recorder is not None:
            recorder.append(tr,decisions,txs,arrivals,self)
        return tr,decisions,records


@torch.no_grad()
def collect_temporal(arch, actor, protocol, *, layout_seed, cohort_seed, prices, version=0,
                     device='cuda:0',greedy=False,frames=False,record=True,trace=None,channel_seed=None):
    world = TemporalWorld(protocol,layout_seed=layout_seed,cohort_seed=cohort_seed,prices=prices,
                          version=version,device=device,channel_seed=channel_seed)
    if trace:
        world.net.post_decode_observer = trace.decoded
    collector = PortfolioPhysicalTrajectoryCollector(arch) if record and arch!='PF' else None
    values = []
    tape = None
    if arch=='P' and frames:
        from .p_scenario import PublicTape
        tape = PublicTape(protocol.arrivals(cohort_seed,0))
        tape.capture_start(world)
    from .p_iteration import capture_schedule
    schedule = capture_schedule(protocol) if tape is not None else ()
    roots=[]
    assigned = omitted = max_eligible = 0
    omitted_ids=set()
    for t in range(protocol.total):
        if frames:
            values.append(capture_public_frame(world.net.states))
        if t in schedule:
            roots.append(tape.at_root())
        tr, decisions, snapshots = world.policy_step(arch,actor,greedy=greedy,record=collector is not None,
                                                     recorder=tape if schedule and t<schedule[-1] else None)
        if tr.physical_tti != t or tr.terminated != (t+1 == protocol.total):
            raise RuntimeError('Mismatched physical clock')
        if arch=='T':
            for c,snap in snapshots.items():
                selected = set(snap.native_trace.selected_ids)
                # Count stable original offers whose active UE was omitted;
                # reconcile the full ledger separately at closure.
                left=[u for u in range(protocol.users) if u not in selected and bool(snap.full_public.eligible[u])]
                max_eligible=max(max_eligible,int(snap.full_public.eligible.sum()))
                omitted+=len(left)
                omitted_ids.update((c,u) for u in left)
        if collector:
            collector.append(tr,actors=snapshots)
        if trace:
            trace.transition(tr,decisions,world.net.cells)
        assigned += sum(int((d.allocation.candidate_by_user_slot>=0).sum()) for d in decisions.values())
    closed = [world.net.cells[c].world.closed for c in range(21)]
    offered, timely, failed, handed = [sum(getattr(x,k) for x in closed) for k in
                                       ('offered_bytes','timely_bytes','failed_bytes','handed_out_bytes')]
    # Each cell: offered (incl. handed-in) = timely + failed + handed out to another cell.
    if offered != timely+failed+handed or any(len(x.costs)!=43 for x in closed):
        raise RuntimeError('Incomplete original-demand ledger')
    traj = collector.freeze() if collector else None
    if traj:
        cumulative=traj.physical_feedback.sum(0)+traj.initialization_feedback
        expected=torch.tensor([(x.reward,*x.costs) for x in closed],dtype=torch.float64)
        if not torch.allclose(cumulative,expected,rtol=1e-9,atol=1e-10):
            raise RuntimeError('Time-resolved reward/40 original UE/3 class costs disagree with closure')
        targets = completed_cohort_targets(traj,prices)
        assert_original_packet_reward_reconciles(targets,timely)
    row = dict(offered_bytes=offered,timely_bytes=timely,failed_bytes=failed,
               physical_ttis=protocol.total,omitted_with_demand=omitted,scheduled_user_rbg_assignments=assigned)
    if arch=='T':
        row['max_eligible']=max_eligible
        row['omitted_originals']=[dict(cell=c,ue=u,offered=closed[c].offered_by_ue[u],
            timely=closed[c].timely_by_ue[u],signed_cost=closed[c].costs[u]) for c,u in sorted(omitted_ids)]
    if tape is not None: row['public_tape']=tuple(roots)
    return (row,traj,tuple(values)) if frames else (row,traj)
