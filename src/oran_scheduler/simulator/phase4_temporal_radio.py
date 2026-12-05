"""Sionna UMa per-receiver CIR evaluated at an absolute physical time.

A realization uses fixed geometry, large/small-scale seed and two CIR samples
at times (0, t*dt). Only the latter is retained. The CFR is expanded only at
the requested frequencies. Each UE sees all 21 sites/sectors' physical links.
Receiver sharding sacrifices cross-UE shadow-fading correlation. Test the
absolute-time replay identity against a dense time window on the installed
Sionna version before interpreting any physical experiment.

Speed: rebuilding a UE's Sionna topology on every query used to dominate the
run time (large-scale parameter correlation matrices are recomputed each
time). With ``persistent_channels`` (default) every UE keeps its own Sionna
UMa instance, built once, together with the random-generator state captured
right after the topology was attached. Each query restores that state and
draws exactly the same random numbers as the rebuild path, so the channel is
bit-for-bit identical (checked in ``tests``), only about 4-5x cheaper.

``channel_batching='cell'`` goes further: one Sionna call draws the channels
of all UEs served by a cell at once (one random stream per cell instead of
per UE). This is a different but equally valid 3GPP realization: it keeps
the spatial correlation of large-scale parameters between UEs of the same
cell, which per-UE sharding drops. It is not bitwise comparable to the
per-UE mode and must be used for whole experiments, not mixed.
"""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
from oran_scheduler.utils.physical_rng import isolated_channel_rng, sionna_device, capture_rng, restore_rng
from dataclasses import replace
import torch
from sionna.phy.channel import cir_to_ofdm_channel
from oran_scheduler.phy.csi import compute_ideal_svd_csi, top2_svd_via_gram
from oran_scheduler.utils.event_rng import event_seed, event_uniform
from .channel import ChannelConfig, attach_topology_to_channel, set_channel_seed, create_uma_channel_model
from .temporal_channel import VelocityWindowFrequencyChannelRuntime
from .topology import TopologyConfig, generate_topology, subset_topology_ues
from .phase4_frequency_geometry import Phase4FrequencyGeometry
from .service_aware_nr_grants import NRBandwidthPart
from .phase6_r_report_adapter import svd_report_to_radio
from .phase4_radio_fidelity import RadioFidelity, quantize_to_cqi_table, cqi_rank_selection
from .phase4_mobility import TTI_SECONDS, displacement_m, topology_at


class ChannelSlice:
    ndim = 7
    frequency_chunk = 12

    def __init__(self, radio, t):
        self.radio, self.tti = radio, t
        self.shape = (1, radio.count, radio.rx, 21, radio.tx, 1, radio.cfg.num_subcarriers)

    def read(self, batch, users, start, stop):
        if batch != 0 or not 0 <= start < stop <= self.shape[-1]:
            raise ValueError('Invalid physical slice')
        freqs = self.radio.runtime.frequencies[start:stop]
        rows = [self.radio.frequency(u,self.tti,freqs)[0,0].permute(3,4,1,0,2) for u in users]
        return torch.stack(rows)


class TemporalRadio:
    def __init__(self, protocol, seed, device, *, channel_seed=None, fidelity=None,
                 persistent_channels=True, cache_ttis='auto', fast_svd=None, channel_batching='ue',
                 batch_ues=20):
        device = sionna_device(device)
        self.fidelity = RadioFidelity() if fidelity is None else fidelity
        self.layout_seed=seed
        self.p,self.seed,self.device=protocol,(seed if channel_seed is None else channel_seed),device
        self.report_seed=self.seed
        p = protocol
        self.count = p.active_cells * p.users
        self.geometry = Phase4FrequencyGeometry(NRBandwidthPart(p.prbs,1 if p.prbs==18 else 16))
        self.cfg = ChannelConfig(num_rbs=p.prbs, antenna_mode='paper',seed=self.seed,device=device)
        if self.fidelity.is_legacy:
            # Exact legacy floats (44 dBm over the reduced band, no noise figure).
            self.power = 10 ** ((44.-30.)/10) / self.cfg.num_subcarriers
            self.noise = 1.380649e-23 * 294. * self.cfg.subcarrier_spacing_hz
        else:
            self.power = self.fidelity.power_per_subcarrier_w(self.cfg.num_subcarriers)
            self.noise = self.fidelity.noise_per_subcarrier_w(self.cfg.subcarrier_spacing_hz)
        associate = self.fidelity.strongest_cell_association
        per_sector = p.users * (self.fidelity.association_pool_factor if associate else 1)
        self.pool_per_sector = per_sector
        with isolated_channel_rng(device):
            self.top = generate_topology(TopologyConfig(num_ut_per_sector=per_sector, seed=seed,
                                             ut_speed_kmh=p.speed_kmh, device=device))
            self.runtime = VelocityWindowFrequencyChannelRuntime(config=self.cfg)
        if self.fidelity.indoor_speed_kmh >= 0:
            self.top = self._indoor_speed(self.top, self.fidelity.indoor_speed_kmh, p.speed_kmh)
        # Slot u (cell u // users, local UE u % users) -> UE index in self.top.
        # Identity unless strongest-cell association picks UEs from a pool.
        self.rx = int(self.runtime.ut_array.num_ant)
        self.tx = int(self.runtime.bs_array.num_ant)
        self.cache = OrderedDict()
        # Enough CIRs to hold every UE for a few TTIs, so the CSI report at
        # t reuses channels already drawn for decoding at t - report_age.
        if cache_ttis == 'auto':
            cache_ttis = self._auto_cache_ttis(device)
        self.cache_ttis = cache_ttis
        self.cache_limit = max(12, cache_ttis * self.count)
        self.persistent_channels = persistent_channels
        # Gram-matrix SVD (much faster on the GPU, equal to round-off). The
        # legacy configuration keeps torch.linalg.svd for bitwise replay.
        self.fast_svd = (not self.fidelity.is_legacy) if fast_svd is None else fast_svd
        self._ue_models = {}
        if channel_batching not in ('ue', 'cell'):
            raise ValueError("channel_batching must be 'ue' or 'cell'")
        self.channel_batching = channel_batching
        if self.fidelity.mobility_update_m > 0 and channel_batching == 'ue' and not persistent_channels:
            raise ValueError('UE mobility needs persistent channels')
        # TTI at which each slot's channel model was last moved (mobility).
        self._moved_at = {}
        # UEs per batched Sionna call (a divisor of users per cell). 20 keeps
        # the peak GPU memory near 6 GB so several worlds fit on one GPU.
        # Batches are cut from each sector's drop (its association pool when
        # strongest-cell association is on). The batch size is part of the
        # random-stream definition, so keep it fixed across GPUs and scale to a
        # bigger GPU by running more worlds in parallel (run_parallel.py).
        self.batch_ues = min(batch_ues, protocol.users)
        if protocol.users % self.batch_ues:
            raise ValueError('batch_ues must divide the number of UEs per cell')
        self._cell_models = {}
        # (batch, t) -> {position in batch: (coeff, delay)} for UEs in the world.
        self._cell_cache = OrderedDict()
        groups = protocol.active_cells * (protocol.users // self.batch_ues)
        self._cell_cache_limit = max(2, cache_ttis * groups)
        self._batch_gain = {}
        self.public_override = None
        self.report_key = None
        self.report = self.rates = self.valid = None
        # Last delivered CSI per UE (measured channel and its report TTI), for
        # fidelity.csi_reuse_last_report. report_tti_by_ue[u] is the TTI of the
        # report the gNB currently holds for u (-1 = none yet).
        self._last_measured = {}
        # Serving cell of every UE (fixed at u // users unless handover moves it),
        # the first CSI occasion each UE may report to its current serving cell
        # (after a handover), and its layer-3 filtered RSRP of every cell in dB
        # (NaN until measured; fidelity.handover only).
        self.serving = [u // p.users for u in range(self.count)]
        self._csi_from = {}
        self.rsrp_db = None
        self.rsrp_updated = -1
        self.report_tti_by_ue = torch.full((self.count,), -1, dtype=torch.long)
        # Reported SVD mode SINRs at full power, [UE, RBG, 2] (for rank adaptation).
        self.mode_sinr = None
        # Measured inter-cell interference per (UE, RBG), W per subcarrier and
        # receive antenna. Zero unless fidelity.interference_aware_csi is on.
        self.interference = None
        self._interference_avg = None
        # What every cell transmitted per TTI (beams and per-stream power), for
        # CSI-IM style measurement of the interference neighbours really caused.
        self.tx_log = OrderedDict()
        # Largest publishable rate in bits/RE, used to normalise features:
        # 8 for the legacy proxy, two layers at CQI 15 for the 3GPP table.
        self.rate_scale = 2 * 7.4063 if self.fidelity.cqi_3gpp_table else 8.
        self.ue_identity = list(range(self.count))
        self.association = None
        if associate:
            self.ue_identity, self.association = self._strongest_cell_drop()
            # Associated UEs come from every pool batch, so allow one cached
            # entry per pool batch and TTI (entries hold only the kept UEs).
            self._cell_cache_limit = max(2, cache_ttis * protocol.active_cells * per_sector // self.batch_ues)
        # Pool UE -> slot, to keep only the world's UEs from a batched draw.
        self._slot_of_identity = {ident: u for u, ident in enumerate(self.ue_identity)}

    @staticmethod
    def _indoor_speed(top, indoor_kmh, outdoor_kmh):
        """Scale indoor UEs' velocity vectors to ``indoor_kmh`` (direction kept).

        Consumes no random numbers, so the drop (positions, indoor flags, LSPs)
        is the same as with one common speed; only the Doppler changes.
        """
        if outdoor_kmh <= 0:
            raise ValueError('indoor_speed_kmh needs a positive protocol speed (it keeps the directions)')
        indoor = top.in_state.to(torch.bool)
        scale = torch.where(indoor, indoor_kmh / outdoor_kmh, 1.0).to(top.ut_velocities.dtype)
        return replace(top, ut_velocities=top.ut_velocities * scale[..., None])

    def _auto_cache_ttis(self, device):
        """How many TTIs of all-UE channels to keep, from free GPU memory.

        One CIR is rx x 21 sectors x tx x ~24 paths complex64 (about 3 MB for
        the 4 x 192 paper arrays). Use at most a quarter of the free memory,
        between 1 and 4 TTIs, so the same code fills an 11 GB card or an
        80 GB one without tuning. CPU worlds keep 2 TTIs.
        """
        if not str(device).startswith('cuda') or not torch.cuda.is_available():
            return 2
        free, _total = torch.cuda.mem_get_info(torch.device(device))
        per_ue = self.rx * 21 * self.tx * 24 * 8
        return int(max(1, min(4, (free // 4) // max(1, per_ue * self.count))))

    def _cir(self, u, t, *, dense=False):
        if not (0 <= u < self.count and 0 <= t < self.p.total):
            raise ValueError('Receiver or TTI outside world')
        if self.channel_batching == 'cell' and not dense:
            return self._cell_cir(u, t)
        key = (u,t)
        if not dense and key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        rt = self.runtime
        with isolated_channel_rng(self.device):
            if self.persistent_channels and not dense:
                model, state = self._ue_model(u)
                if self.fidelity.mobility_update_m > 0:
                    model, state = self._move_ue(u, t)
                restore_rng(state)
            else:
                model = rt.channel_model
                model.reset_topology()
                self._attach_ue(model, u)
            # Avoid a horizon-length time axis. Draw two samples even at t=0
            # so path/angle random draw shapes stay invariant across queries.
            samples = max(2,t+1) if dense else 2
            fs = 2000. if dense else 2000./max(t,1)
            coeff,delay = model(1,samples,fs)[:2]
            index = t if dense else int(t>0)
            pair = coeff[...,index:index+1].clone(), delay
        if not dense:
            self.cache[key] = pair
            if len(self.cache)>self.cache_limit:
                self.cache.popitem(last=False)
        return pair

    def _cell_cir(self, u, t):
        """UE ``u``'s CIR sliced from its batch's draw.

        A batch is ``batch_ues`` consecutive UEs of one sector's drop (pool).
        One Sionna call draws the whole batch; only the slices of UEs that
        are in the world are kept (cloned, so the batch tensor is freed).
        """
        group, j = divmod(self.ue_identity[u], self.batch_ues)
        key = (group, t)
        kept = self._cell_cache.get(key)
        if kept is None:
            coeff, delay = self._cell_draw(group, t)
            first = group * self.batch_ues
            # Sionna axes: coeff [B, rx(UE), ...], delay [B, rx(UE), tx, P].
            kept = {i: (coeff[:, i:i+1].clone(), delay[:, i:i+1].clone()) for i in range(self.batch_ues)
                    if first + i in self._slot_of_identity}
            self._cell_cache[key] = kept
            if len(self._cell_cache) > self._cell_cache_limit:
                self._cell_cache.popitem(last=False)
        else:
            self._cell_cache.move_to_end(key)
        return kept[j]

    def _cell_draw(self, group, t):
        """One batched draw for pool batch ``group`` at TTI ``t``."""
        with isolated_channel_rng(self.device):
            model, state = self._cell_model(group)
            if self.fidelity.mobility_update_m > 0:
                model, state = self._move_group(group, t)
            restore_rng(state)
            coeff, delay = model(1, 2, 2000./max(t,1))[:2]
        return coeff[..., int(t>0):int(t>0)+1], delay

    def _cell_model(self, group):
        """Persistent UMa instance for one batch of UEs dropped in the same sector."""
        entry = self._cell_models.get(group)
        if entry is None:
            rt = self.runtime
            model = create_uma_channel_model(self.cfg, rt.bs_array, rt.ut_array)
            cell, part = divmod(group * self.batch_ues, self.pool_per_sector)
            set_channel_seed(event_seed(self.seed,'uma-cell',cell,part) % (2**31-1))
            ues = torch.arange(group*self.batch_ues, (group+1)*self.batch_ues, device=self.device)
            attach_topology_to_channel(model, subset_topology_ues(topology=self.top, global_ue_indices=ues))
            entry = self._cell_models[group] = (model, capture_rng())
        return entry

    def _move_group(self, group, t):
        """Move a batch's channel model to the UEs' positions at TTI ``t`` (cell batching).

        Same rule as ``_move_ue``, for the whole batch at once: when its fastest
        UE has travelled ``mobility_update_m`` since the last update, every UE
        of the batch is re-attached at its current position with the batch's
        own seed (random large-scale parameters kept, geometry updated).
        Must be called inside ``isolated_channel_rng``.
        """
        entry = self._cell_models[group]
        key = ('group', group)
        last = self._moved_at.get(key, 0)
        ues = torch.arange(group*self.batch_ues, (group+1)*self.batch_ues, device=self.device)
        speed = float(self.top.ut_velocities[0, ues, :2].norm(dim=-1).max())
        if speed * (t - last) * TTI_SECONDS < self.fidelity.mobility_update_m:
            return entry
        model = entry[0]
        cell, part = divmod(group * self.batch_ues, self.pool_per_sector)
        set_channel_seed(event_seed(self.seed,'uma-cell',cell,part) % (2**31-1))
        attach_topology_to_channel(model, topology_at(self.top, t * TTI_SECONDS, ues))
        entry = self._cell_models[group] = (model, capture_rng())
        self._moved_at[key] = t
        return entry

    def _attach_ue(self, model, u):
        """Seed slot ``u``'s channel stream and attach its one-UE topology."""
        self._attach_identity(model, self.ue_identity[u])

    def _attach_identity(self, model, ident):
        set_channel_seed(event_seed(self.seed,'uma',ident) % (2**31-1))
        sub = subset_topology_ues(topology=self.top, global_ue_indices=torch.tensor([ident],device=self.device))
        attach_topology_to_channel(model,sub)

    def _wideband_gain(self, ident):
        """Large-scale gain of pool UE ``ident`` to every sector at t = 0.

        Sum of path powers over all antenna pairs: path loss, shadowing and
        antenna pattern, essentially free of fast fading. Uses exactly the
        random stream the UE's channel will use later (its own stream, or its
        batch's draw at t = 0 with cell batching).
        """
        if self.channel_batching == 'cell':
            group, j = divmod(ident, self.batch_ues)
            if group not in self._batch_gain:
                coeff = self._cell_draw(group, 0)[0][..., 0]   # [1, batch, rx, bs, tx, paths]
                self._batch_gain[group] = coeff.abs().square().sum((0, 2, 4, 5)).double().cpu()
            return self._batch_gain[group][j]
        model = self.runtime.channel_model
        with isolated_channel_rng(self.device):
            model.reset_topology()
            self._attach_identity(model, ident)
            coeff = model(1, 2, 2000.)[0][..., 0]          # [1, 1, rx, bs, tx, paths]
        return coeff.abs().square().sum((0, 1, 2, 4, 5)).double().cpu()

    def _strongest_cell_drop(self):
        """Pick ``users`` pool UEs per active cell whose strongest cell it is."""
        p, factor = self.p, self.fidelity.association_pool_factor
        key = json.dumps(dict(seed=self.layout_seed, channel_seed=self.seed, users=p.users, factor=factor,
                              speed=p.speed_kmh, cells=p.active_cells, carrier=self.cfg.carrier_frequency_hz,
                              version=1, **({} if self.channel_batching == 'ue' else
                                            dict(batching='cell', batch_ues=self.batch_ues)),
                              **({} if self.fidelity.indoor_speed_kmh < 0 else
                                 dict(indoor_speed=self.fidelity.indoor_speed_kmh))), sort_keys=True)
        cache_dir = Path(os.environ.get('ORAN_ASSOCIATION_CACHE', Path.home() / '.cache' / 'oran_association'))
        cache = cache_dir / (hashlib.sha256(key.encode()).hexdigest()[:24] + '.json')
        if cache.exists():
            stored = json.loads(cache.read_text())
            return stored['identity'], stored['stats']
        pool = int(self.top.ut_loc.shape[1])
        members = {c: [] for c in range(p.active_cells)}
        gaps = []
        # Scan the pool in a seeded random order so no sector's drop area is
        # preferred when a cell fills up.
        order = torch.randperm(pool, generator=torch.Generator().manual_seed(
            event_seed(self.seed, 'association-order') % (2**63-1))).tolist()
        for ident in order:
            gain = self._wideband_gain(ident)
            best = int(gain.argmax())
            if best in members and len(members[best]) < p.users:
                members[best].append(ident)
            # Gap to the cell the UE was dropped in, for the record.
            dropped = ident // (p.users * factor)
            gaps.append(float(10 * torch.log10(gain.max() / gain[dropped])))
            if all(len(v) == p.users for v in members.values()):
                break
        short = {c: len(v) for c, v in members.items() if len(v) < p.users}
        if short:
            raise RuntimeError(f'Association pool too small for cells {short}; raise association_pool_factor')
        identity = [ident for c in range(p.active_cells) for ident in members[c]]
        gaps_t = torch.tensor(gaps, dtype=torch.float64)
        stats = dict(pool_ues_measured=len(gaps), pool_size=pool,
                     dropped_sector_not_strongest=round(float((gaps_t > 0).double().mean()), 4),
                     dropped_sector_gap_db_q50_90=[round(float(x), 2) for x in
                                                   torch.quantile(gaps_t, torch.tensor([.5, .9], dtype=torch.float64))])
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dict(key=json.loads(key), identity=identity, stats=stats)))
        return identity, stats

    def _ue_model(self, u):
        """Persistent per-UE UMa instance and the RNG state right after attach.

        Must be called inside ``isolated_channel_rng``.
        """
        entry = self._ue_models.get(u)
        if entry is None:
            rt = self.runtime
            model = create_uma_channel_model(self.cfg, rt.bs_array, rt.ut_array)
            self._attach_ue(model, u)
            entry = self._ue_models[u] = (model, capture_rng())
        return entry

    def _move_ue(self, u, t):
        """Move slot ``u``'s channel model to its position at TTI ``t`` if it has travelled far enough.

        Re-attaching with the UE's own seed replays the same random draws, so the
        UE keeps its shadowing, spreads and LOS draw; only geometry changes.
        Must be called inside ``isolated_channel_rng``.
        """
        entry = self._ue_models[u]
        ident = self.ue_identity[u]
        last = self._moved_at.get(u, 0)
        if displacement_m(self.top, ident, (t - last) * TTI_SECONDS) < self.fidelity.mobility_update_m:
            return entry
        model = entry[0]
        set_channel_seed(event_seed(self.seed, 'uma', ident) % (2**31-1))
        ues = torch.tensor([ident], device=self.device)
        attach_topology_to_channel(model, topology_at(self.top, t * TTI_SECONDS, ues))
        entry = self._ue_models[u] = (model, capture_rng())
        self._moved_at[u] = t
        return entry

    def frequency(self, u, t, frequencies, serving=None):
        a,tau = self._cir(u,t)
        if serving is not None:
            a = a[:,:,:,serving:serving+1]
            # Sionna delay axes are [B,R,T,P] or [B,R,Ra,T,Ta,P].
            if tau.ndim == 4:
                tau = tau[:,:,serving:serving+1]
            elif tau.ndim == 6:
                tau = tau[:,:,:,serving:serving+1]
            else:
                raise ValueError('Unexpected Sionna path delay axes')
        return cir_to_ofdm_channel(frequencies,a,tau,normalize=False)

    def frame(self,t):
        return ChannelSlice(self,t)

    def publish(self, decision_tti):
        key = self.p.report_time(decision_tti)
        if self.public_override is not None and decision_tti in self.public_override:
            entry = self.public_override[decision_tti]
            self.report_key,self.report,self.rates,self.valid = entry[:4]
            self.interference = entry[4] if len(entry) > 4 else None
            return
        if self.report is not None and key == self.report_key:
            return
        centers = [(a+b)//2 for a,b in self.geometry.sc_spans]
        mids = self.runtime.frequencies[centers]
        measure_interference = self.fidelity.interference_aware_csi
        received = []
        valid = []
        fresh = []
        interference = []
        reuse = self.fidelity.csi_reuse_last_report
        handover = self.fidelity.handover
        l3 = 1 / 2 ** (self.fidelity.handover_l3_k / 4)
        for u in range(self.count):
            known = key is not None and event_uniform(self.report_seed,'report-delivered',u,key) >= self.p.missing
            if handover and key is not None and key < self._csi_from.get(u, -1):
                known = False           # no CSI to the new cell yet
            fresh.append(known)
            serving = self.serving[u]
            if not known and reuse and u in self._last_measured:
                # Lost report: keep the last delivered one (older channel, older interference average).
                measured = self._last_measured[u]
                interference.append(torch.zeros(18,device=self.device))
                valid.append(True)
            elif not known:
                valid.append(False)
                measured = torch.zeros((18,self.rx,self.tx),dtype=torch.complex64,device=self.device)
                interference.append(torch.zeros(18,device=self.device))
            else:
                valid.append(True)
                if measure_interference:
                    # All 21 sectors at the CSI occasion. Sionna CFR axes are
                    # [batch, rx, rx_ant, bs, tx_ant, time, freq] -> [RBG, BS, RX, TX].
                    every = self.frequency(u,key,mids)[0,0,:,:,:,0,:].permute(3,1,0,2)
                    sample = every[:,serving]
                    interference.append(self._measured_interference(every, serving, key))
                    if handover:
                        self._measure_rsrp(u, every, l3, key)
                else:
                    sample = self.frequency(u,key,mids,serving)[0,0,:,0,:,0,:].permute(2,0,1)
                g = torch.Generator(device=self.device).manual_seed(event_seed(self.report_seed,'measurement',u,key)%(2**63-1))
                error = torch.randn(sample.shape, generator=g,device=self.device,dtype=sample.dtype)
                measured = sample + error * (sample.abs().square().mean()*10**(self.p.nmse_db/10)).sqrt()
                if reuse:
                    self._last_measured[u] = measured
                self.report_tti_by_ue[u] = key
            if not valid[-1]:
                self.report_tti_by_ue[u] = -1
            received.append(measured)
        h = torch.stack(received)[None]
        if measure_interference:
            latest = torch.stack(interference)
            a = self.fidelity.interference_filter
            new = torch.tensor(fresh, device=self.device)[:, None]
            if a < 1 and self._interference_avg is not None:
                latest = torch.where(new, a * latest + (1 - a) * self._interference_avg, self._interference_avg)
            elif reuse and self._interference_avg is not None:
                # A reused report keeps the interference measured with it.
                latest = torch.where(new, latest, self._interference_avg)
            self._interference_avg = latest
            self.interference = latest
            disturbance = (self.noise + self.interference)[None, :, :, None]
        else:
            self.interference = None
            disturbance = self.noise
        if self.fast_svd:
            singular = top2_svd_via_gram(h)[1]
        else:
            singular = torch.linalg.svdvals(h)[...,:2]
        modes = singular.square() * self.power/disturbance
        one = torch.log2(1+modes[...,0])
        two = torch.log2(1+modes/2).sum(-1)
        weights = one.new_tensor([b-a for a,b in self.geometry.sc_spans])
        self.report = replace(
            compute_ideal_svd_csi(h[:,:,:,None,None],one*weights,two*weights,fast_svd=self.fast_svd),
            rbg_subcarrier_spans=self.geometry.sc_spans,
        )
        self.valid = torch.tensor(valid,device=self.device)
        self.mode_sinr = modes[0]
        if self.fidelity.rank_adaptation == 'cqi_olla':
            # UE-side rank indicator from the CQI-table rate, consistent with the published CQI.
            rank, self.rates = cqi_rank_selection(modes[0], weights)
            rank = torch.where(self.valid, rank, 1)
            self.report = replace(self.report, recommended_rank=rank[None])
        elif self.fidelity.rank_adaptation == 'rank1':
            self.rates = quantize_to_cqi_table(one[0], 1)
            self.report = replace(self.report, recommended_rank=torch.ones_like(self.report.recommended_rank))
        elif self.fidelity.cqi_3gpp_table:
            # One CQI per codeword (TS 38.214 table 2), at the rank the UE prefers.
            rank_two = two > one
            best = torch.where(rank_two, two, one)[0]
            self.rates = quantize_to_cqi_table(best, torch.where(rank_two[0], 2., 1.))
        else:
            # Four-bit public solo-SE proxy, bounded to [0,8] bits/RE. A strictly
            # positive minimum scheduling prior is used only for missing reports.
            self.rates = (torch.maximum(one,two)[0].clamp(0,8)*15/8).round()*8/15
        self.rates[~self.valid] = .1
        self.report_key = key

    def transmit_rank(self, backoff_db):
        """Rank the gNB transmits per UE, [1, UE], given OLLA back-offs [UE] in dB.

        With ``rank_adaptation='cqi_olla'`` the UE's reported rank is lowered
        to 1 when, after its OLLA back-off, rank 1 has the larger CQI rate
        (the gNB may lower the reported rank, never raise it). Otherwise the
        reported rank is returned unchanged.
        """
        reported = self.report.recommended_rank
        if self.fidelity.rank_adaptation != 'cqi_olla':
            return reported
        weights = self.mode_sinr.new_tensor([b - a for a, b in self.geometry.sc_spans])
        backoff = torch.as_tensor(backoff_db, dtype=self.mode_sinr.dtype, device=self.mode_sinr.device)
        rank, _ = cqi_rank_selection(self.mode_sinr, weights, backoff)
        return torch.minimum(rank[None], reported)

    def transmit_rates(self, rank, backoff_db):
        """Scheduler rate estimate [UE, RBG] in bits/RE after OLLA back-off.

        CQI-table rate of each UE at the rank it will be sent with (``rank``,
        [1, UE]) with its SINRs lowered by ``backoff_db`` ([UE], dB). UEs
        without any report keep the 0.1 bits/RE placeholder.
        """
        backoff = torch.as_tensor(backoff_db, dtype=self.mode_sinr.dtype, device=self.mode_sinr.device)
        modes = self.mode_sinr * (10 ** (-backoff / 10))[:, None, None]
        one = quantize_to_cqi_table(torch.log2(1 + modes[..., 0]), 1)
        two = quantize_to_cqi_table(torch.log2(1 + modes / 2).sum(-1), 2)
        rates = torch.where((rank[0] == 2)[:, None], two, one)
        rates[~self.valid] = .1
        return rates

    def record_transmissions(self, tti, transmissions):
        """Keep each cell's beams and per-stream power for TTI ``tti``.

        Stored as W [cell, RBG, TX, max layers] (zero-padded) and scale
        [cell, RBG] = power / layers, the same equal-stream-power model the
        decoder uses for scheduled interference. Only recent TTIs are kept.
        """
        layers = [max((b.precoder.shape[1] for b in getattr(tx, 'bands', ())), default=0)
                  for tx in transmissions.values()]
        width = max([1] + layers)
        cells = len(transmissions)
        W = torch.zeros((cells, 18, self.tx, width), dtype=torch.complex64, device=self.device)
        scale = torch.zeros((cells, 18), device=self.device)
        for cid, tx in transmissions.items():
            for band in getattr(tx, 'bands', ()):
                L = band.precoder.shape[1]
                W[cid, band.rbg_index, :, :L] = band.precoder
                scale[cid, band.rbg_index] = tx.tx_power_w / L
        self.tx_log[tti] = (W, scale)
        while len(self.tx_log) > 2 * (self.p.report_age + self.p.report_period) + 2:
            self.tx_log.popitem(last=False)

    def _measured_interference(self, every, serving, key):
        """CSI-IM style interference measurement for one UE, per RBG.

        ``every`` is the UE's channel to all sectors at the CSI occasion,
        [RBG, BS, RX, TX]. With ``interference_measurement='scheduled'`` the
        UE sees what the other cells really transmitted in TTI ``key``:
        sum over neighbours j of (P_j / L_j) * ||H_j W_j||^2. Otherwise (or
        before any transmission was logged) every other sector is treated as
        fully loaded, spreading its power evenly over its ports. The result
        is the mean power per receive antenna, as a scalar CQI uses it.
        """
        logged = self.tx_log.get(key) if self.fidelity.interference_measurement == 'scheduled' else None
        if logged is None:
            gain = every.abs().square().sum((-1, -2))          # [RBG, BS]
            gain[:, serving] = 0
            return gain.sum(-1) * self.power / (self.tx * self.rx)
        W, scale = logged
        cells = W.shape[0]
        h = every[:, :cells].permute(1, 0, 2, 3)               # [cell, RBG, RX, TX]
        received = torch.einsum('crxt,crtl->crxl', h, W).abs().square().sum((-1, -2)) * scale
        received[serving] = 0
        total = received.sum(0)
        active = self.p.active_cells
        if self.fidelity.background_load and active < every.shape[1]:
            # Sectors outside the simulated area: full load, isotropic (as at decode).
            total = total + every[:, active:].abs().square().sum((1, 2, 3)) * self.power / self.tx
        return total / self.rx

    def _measure_rsrp(self, u, every, alpha, key):
        """Layer-3 filtered RSRP of every cell for UE ``u`` (TS 38.331 5.5.3.2, in dB).

        RSRP = average received power per resource element and antenna pair of
        each cell's reference signal, here the CSI-RS channel ``every``
        [RBG, BS, RX, TX] measured at the CSI occasion. Only differences
        between cells matter for the A3 event, so the absolute scale is the
        per-subcarrier transmit power over one antenna pair.
        """
        rsrp = 10 * torch.log10((every.abs().square().mean((0, 2, 3)) * self.power).clamp_min(1e-30))
        if self.rsrp_db is None:
            self.rsrp_db = torch.full((self.count, rsrp.numel()), float('nan'), device=self.device)
        old = self.rsrp_db[u]
        self.rsrp_db[u] = torch.where(torch.isnan(old), rsrp, (1 - alpha) * old + alpha * rsrp)
        self.rsrp_updated = key

    def set_serving(self, u, cell, csi_from_tti):
        """Hand UE ``u`` over to ``cell``: forget its CSI; it reports again from ``csi_from_tti`` on.

        The report the gNB holds now describes the old cell's channel, so the
        UE counts as "no report" (placeholder rate, rank 1) until its first
        CSI occasion at or after ``csi_from_tti`` is delivered.
        """
        self.serving[u] = cell
        self._csi_from[u] = csi_from_tti
        self._last_measured.pop(u, None)
        if self.report is not None:
            self.valid[u] = False
            self.rates[u] = .1
            self.report_tti_by_ue[u] = -1
            rank = self.report.recommended_rank.clone()
            rank[..., u] = 1
            self.report = replace(self.report, recommended_rank=rank)

    def public_features(self, cid, public, local_to_global=None):
        t = public.tti_index
        self.publish(t)
        if local_to_global is None:
            users = range(self.p.users)
            local_to_global = {u: cid*self.p.users+u for u in users}
        else:
            users = range(40)
        # Never pass unreported UE CSI into public descriptors or pair features.
        local = {u: g for u, g in local_to_global.items() if self.valid[g]}
        f = svd_report_to_radio(report=self.report,local_to_global=local,admitted_ues=tuple(users),
                 report_tti=self.report_key or 0,decision_tti=t,
                 power_per_subcarrier_w=self.power,noise_per_subcarrier_w=self.noise,
                 rbg_sc_spans=self.geometry.sc_spans)
        edge, ue = f.edge.clone(), f.ue_radio.clone()
        for u,g in local.items():
            value = self.rates[g].cpu()/self.rate_scale
            edge[u,:,0] = value
            edge[u,:,4] = 4/8
            ue[u,0:2] = value.mean()
        return replace(f,edge=edge,ue_radio=ue,source_id='published:temporal-uma-noisy-svd-cqi4')
