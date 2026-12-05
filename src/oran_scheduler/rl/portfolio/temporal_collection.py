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
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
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
                 channel_seed=None, fidelity=None, radio_options=None, pf_buffer_aware=False):
        """``fidelity`` selects the link-level fixes (default: legacy behaviour).

        ``radio_options`` are passed to :class:`TemporalRadio` (e.g.
        ``channel_batching='cell'`` for the fast batched channel mode).
        ``pf_buffer_aware`` makes the PF baseline allocate only the RBGs a
        UE's queue needs (see ``reported_su_pf_allocation``).
        """
        self.pf_buffer_aware = pf_buffer_aware
        self._transmit_report = None
        p = self.p = protocol
        self.fidelity = RadioFidelity() if fidelity is None else fidelity
        device = sionna_device(device)
        self.seed, self.device = cohort_seed, device
        self.hypothetical = public_prefix is not None
        self.price_identity = (version, prices.detach().cpu().double().tolist())
        self.arrivals=lambda t:p.arrivals(cohort_seed,t)
        self.radio = TemporalRadio(p, layout_seed, device, channel_seed=channel_seed, fidelity=self.fidelity,
                                   **(radio_options or {}))
        if public_prefix is not None:
            self.radio.public_override = public_prefix.reports
        self.pf = [PublicACKPFHistory(p.users) for _ in range(p.active_cells)]
        la = LinkAdaptationConfig(device=device)
        clock = Phase4CohortConfig(p.injection,p.deadline,p.ack_delay)
        cells = {}
        users = tuple(range(p.users))
        for c in range(21):
            active = c < p.active_cells
            flows = [QoSFlowSpec(u,'service',p.five_qi_for(u),10,pdb_ttis=p.deadline_for(u),
                                 max_queue_bytes=p.max_queue_for(u))
                     for u in users]
            packet = Phase4PacketWorld(num_ues=40,flows=flows,origin_cell_id=c,
                         seed=cohort_seed+c,feedback_delay_ttis=p.ack_delay,max_transmissions=3,
                         harq_processes=p.harq_processes)
            region = PDSCHDataRegion() if self.fidelity.data_re_per_prb == 156 else PDSCHDataRegion(
                num_pdsch_symbols=13, dmrs_re_per_prb={144: 12, 132: 24}[self.fidelity.data_re_per_prb])
            grants = NRGrantAssembler(bandwidth=self.radio.geometry.bandwidth,region=region,
                                      channel_num_prbs=p.prbs)
            def reject(*args):
                raise RuntimeError('Links must be supplied by the coupled decoder')
            # Even silent cells retain the configured zero-demand flow identities.
            # The feature builder must admit every UE whose flow exists; an
            # inactive cell remains silent and receives no packet arrivals.
            world = Phase4TrainingWorld(packet_world=packet,grants=grants,
                class_by_flow={(u,'service'):p.class_for(u) for u in users},link_provider=reject,
                radio_provider=(lambda obs,c=c:self.radio.public_features(c,obs)) if active else None,
                admitted_ues=users,config=clock,require_radio_for_step=False)
            world.dual.initialize_frozen([prices[c].tolist()],version=version)
            cells[c] = LocalCell(world,{u:c*p.users+u for u in users} if active else {},la)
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

    def _gnb_view(self):
        r, olla = self.radio, self.net.olla
        rank_on = self.fidelity.rank_adaptation == 'cqi_olla'
        if olla is None or not (rank_on or self.fidelity.olla_scheduler_rates):
            return r.report, r.rates
        t = self.net.states[0].tti_index
        if self._transmit_report is None or self._transmit_report[0] != t:
            backoff = olla.offsets(r.count // self.p.users, self.p.users)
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
        rates = self.scheduler_rates()[c*self.p.users:(c+1)*self.p.users]
        score = rates.mean(dim=1).cpu().tolist()
        ids = sorted((u for u in range(self.p.users) if state.tensors.eligible[u]),
                     key=lambda u:(-score[u]/max(hist.floor,hist.averages[u]),u))
        return state, rates, ids

    def policy_step(self, arch, actor, *, greedy, record=True, forced_actions=None, recorder=None, policy_seed=None):
        r = self.radio
        t = self.net.states[0].tti_index
        decisions,txs,counts,records = {},{},{},{}
        for c in range(21):
            matrix = torch.full((8,18),-1,device=self.device,dtype=torch.long)
            dec = DownlinkSchedulingDecision(CellAllocation(matrix),(),None)
            tx = (BackgroundCell(c,t,r.power) if c >= self.p.active_cells and self.fidelity.background_load
                  else SilentCell(c,t))
            if c < self.p.active_cells:
                state,rates,ids = self.policy_inputs(c)
                mapping = self.net.cells[c].global_ue_by_local
                if arch=='PF':
                    from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
                    shortlist=shortlist_with_required_retries(state,ids)
                    allowed=torch.zeros(self.p.users,dtype=torch.bool,device=self.device)
                    if shortlist:allowed[list(shortlist)]=True
                    matrix = reported_su_pf_allocation(public=state.packets,
                       eligible=allowed & state.tensors.eligible[:self.p.users].to(self.device),
                       reported_scores=rates,history=self.pf[c],retry_reservations=state.retry_reservations,
                       **({'data_re_per_rbg': rates.new_tensor([(b-a)*self.fidelity.data_re_per_prb/12
                                                                 for a,b in r.geometry.sc_spans])}
                          if self.pf_buffer_aware else {}))
                    physical_matrix=matrix
                    positions=torch.full((self.p.users+1,),-1,dtype=torch.long,device=self.device)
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
                        full[:self.p.users] = rates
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
        arrivals = self.arrivals(t+1)
        if recorder is not None:
            recorder.capture_start(self)
        self.net.public_grant_observer=recorder.record_headers if recorder is not None else None
        try:
            tr = self.net.step(decisions=decisions,transmissions=txs,current_h_freq=r.frame(t),
                               next_arrivals=arrivals,prefix_counts=counts)
        finally:
            self.net.public_grant_observer=None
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
    offered, timely, failed = [sum(getattr(x,k) for x in closed) for k in ('offered_bytes','timely_bytes','failed_bytes')]
    if offered != timely+failed or any(len(x.costs)!=43 for x in closed):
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
