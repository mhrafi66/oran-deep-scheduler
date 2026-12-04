"""Check: CSI-IM interference measurement equals the decoder's scheduled-beam interference (same TTI, same UE)."""
import sys, torch
sys.path.insert(0, 'src')
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
from oran_scheduler.simulator.phase4_coupled_phy import scheduled_interference_covariance
p = TemporalProtocol(active_cells=3, users=20, injection=10)
w = TemporalWorld(p, layout_seed=27111901, cohort_seed=91000, prices=torch.zeros(21, 43, dtype=torch.float64),
                  version=0, device='cuda:0', fidelity=RadioFidelity.realistic())
captured = {}
orig = w.net.transmission_observer
w.net.transmission_observer = lambda t, tx: (orig(t, tx), captured.__setitem__(t, tx))
r = w.radio
for t in range(4):
    w.policy_step('PF', None, greedy=True, record=False)
t = 3; txs = captured[t]
mids = r.runtime.frequencies[[(a + b) // 2 for a, b in r.geometry.sc_spans]]
for u in (0, 5, 25, 47):
    s = u // p.users
    every = r.frequency(u, t, mids)[0, 0, :, :, :, 0, :].permute(3, 1, 0, 2)          # [RBG, BS, RX, TX]
    mine = r._measured_interference(every, s, t)
    allbs = every.permute(0, 1, 2, 3)[:, None, None]                                  # [RBG(as UE),1,1,BS,RX,TX]
    ref = torch.stack([torch.diagonal(scheduled_interference_covariance(
        all_bs_channel=allbs[k:k+1], serving_cell_index=s, rbg_index=k, transmissions=txs)[0, 0, 0]).real.mean()
        for k in range(18)])
    print(u, 'mine', [f'{x:.2e}' for x in mine[:4].tolist()], 'decoder', [f'{x:.2e}' for x in ref[:4].tolist()],
          'max rel diff', float(((mine - ref).abs() / ref.clamp_min(1e-30)).max()))
