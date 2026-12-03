"""Sionna UMa per-receiver CIR evaluated at an absolute physical time.

A realization uses fixed geometry, large/small-scale seed and two CIR samples
at times (0, t*dt). Only the latter is retained. The CFR is expanded only at
the requested frequencies. Each UE sees all 21 sites/sectors' physical links.
Receiver sharding sacrifices cross-UE shadow-fading correlation. Test the
absolute-time replay identity against a dense time window on the installed
Sionna version before interpreting any physical experiment.
"""
from collections import OrderedDict
from oran_scheduler.utils.physical_rng import isolated_channel_rng, sionna_device
from dataclasses import replace
import torch
from sionna.phy.channel import cir_to_ofdm_channel
from oran_scheduler.phy.csi import compute_ideal_svd_csi
from oran_scheduler.utils.event_rng import event_seed, event_uniform
from .channel import ChannelConfig, attach_topology_to_channel, set_channel_seed
from .temporal_channel import VelocityWindowFrequencyChannelRuntime
from .topology import TopologyConfig, generate_topology, subset_topology_ues
from .phase4_frequency_geometry import Phase4FrequencyGeometry
from .service_aware_nr_grants import NRBandwidthPart
from .phase6_r_report_adapter import svd_report_to_radio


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
    def __init__(self, protocol, seed, device, *, channel_seed=None):
        device = sionna_device(device)
        self.layout_seed=seed
        self.p,self.seed,self.device=protocol,(seed if channel_seed is None else channel_seed),device
        self.report_seed=self.seed
        p = protocol
        self.count = p.active_cells * p.users
        self.geometry = Phase4FrequencyGeometry(NRBandwidthPart(p.prbs,1 if p.prbs==18 else 16))
        self.cfg = ChannelConfig(num_rbs=p.prbs, antenna_mode='paper',seed=self.seed,device=device)
        self.power = 10 ** ((44.-30.)/10) / self.cfg.num_subcarriers
        self.noise = 1.380649e-23 * 294. * self.cfg.subcarrier_spacing_hz
        with isolated_channel_rng(device):
            self.top = generate_topology(TopologyConfig(num_ut_per_sector=p.users, seed=seed,
                                             ut_speed_kmh=p.speed_kmh, device=device))
            self.runtime = VelocityWindowFrequencyChannelRuntime(config=self.cfg)
        self.rx = int(self.runtime.ut_array.num_ant)
        self.tx = int(self.runtime.bs_array.num_ant)
        self.cache = OrderedDict()
        self.public_override = None
        self.report_key = None
        self.report = self.rates = self.valid = None

    def _cir(self, u, t, *, dense=False):
        if not (0 <= u < self.count and 0 <= t < self.p.total):
            raise ValueError('Receiver or TTI outside world')
        key = (u,t)
        if not dense and key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        rt = self.runtime
        with isolated_channel_rng(self.device):
            rt.channel_model.reset_topology()
            set_channel_seed(event_seed(self.seed,'uma',u) % (2**31-1))
            sub = subset_topology_ues(topology=self.top, global_ue_indices=torch.tensor([u],device=self.device))
            attach_topology_to_channel(rt.channel_model,sub)
            # Avoid a horizon-length time axis. Draw two samples even at t=0
            # so path/angle random draw shapes stay invariant across queries.
            samples = max(2,t+1) if dense else 2
            fs = 2000. if dense else 2000./max(t,1)
            coeff,delay = rt.channel_model(1,samples,fs)[:2]
            index = t if dense else int(t>0)
            pair = coeff[...,index:index+1].clone(), delay
        if not dense:
            self.cache[key] = pair
            if len(self.cache)>12:
                self.cache.popitem(last=False)
        return pair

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
            self.report_key,self.report,self.rates,self.valid = self.public_override[decision_tti]
            return
        if self.report is not None and key == self.report_key:
            return
        centers = [(a+b)//2 for a,b in self.geometry.sc_spans]
        mids = self.runtime.frequencies[centers]
        received = []
        valid = []
        for u in range(self.count):
            known = key is not None and event_uniform(self.report_seed,'report-delivered',u,key) >= self.p.missing
            valid.append(known)
            if not known:
                measured = torch.zeros((18,self.rx,self.tx),dtype=torch.complex64,device=self.device)
            else:
                sample = self.frequency(u,key,mids,u//self.p.users)[0,0,:,0,:,0,:].permute(2,0,1)
                g = torch.Generator(device=self.device).manual_seed(event_seed(self.report_seed,'measurement',u,key)%(2**63-1))
                error = torch.randn(sample.shape, generator=g,device=self.device,dtype=sample.dtype)
                measured = sample + error * (sample.abs().square().mean()*10**(self.p.nmse_db/10)).sqrt()
            received.append(measured)
        h = torch.stack(received)[None]
        modes = torch.linalg.svdvals(h)[...,:2].square() * self.power/self.noise
        one = torch.log2(1+modes[...,0])
        two = torch.log2(1+modes/2).sum(-1)
        weights = one.new_tensor([b-a for a,b in self.geometry.sc_spans])
        self.report = replace(
            compute_ideal_svd_csi(h[:,:,:,None,None],one*weights,two*weights),
            rbg_subcarrier_spans=self.geometry.sc_spans,
        )
        self.valid = torch.tensor(valid,device=self.device)
        # Four-bit public solo-SE proxy, bounded to [0,8] bits/RE. A strictly
        # positive minimum scheduling prior is used only for missing reports.
        self.rates = (torch.maximum(one,two)[0].clamp(0,8)*15/8).round()*8/15
        self.rates[~self.valid] = .1
        self.report_key = key

    def public_features(self, cid, public):
        t = public.tti_index
        self.publish(t)
        users = range(self.p.users)
        # Never pass unreported UE CSI into public descriptors or pair features.
        local = {u:cid*self.p.users+u for u in users if self.valid[cid*self.p.users+u]}
        f = svd_report_to_radio(report=self.report,local_to_global=local,admitted_ues=tuple(users),
                 report_tti=self.report_key or 0,decision_tti=t,
                 power_per_subcarrier_w=self.power,noise_per_subcarrier_w=self.noise,
                 rbg_sc_spans=self.geometry.sc_spans)
        edge, ue = f.edge.clone(), f.ue_radio.clone()
        for u,g in local.items():
            value = self.rates[g].cpu()/8
            edge[u,:,0] = value
            edge[u,:,4] = 4/8
            ue[u,0:2] = value.mean()
        return replace(f,edge=edge,ue_radio=ue,source_id='published:temporal-uma-noisy-svd-cqi4')
