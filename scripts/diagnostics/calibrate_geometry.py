"""Coupling gain and downlink geometry CDFs for 3GPP calibration (audit step 1, item 4).

3GPP calibrates system simulators with two large-scale KPIs (TR 38.901
section 7.8, IMT-2020 evaluation in TR 37.910):

* coupling gain = received power - transmitted power for the serving cell
  (path loss, shadowing, O2I loss, antenna element gains, averaged over fast
  fading; no beamforming gain), and
* downlink geometry = wideband SINR with every cell transmitting at full
  power: serving power / (sum of other cells' power + noise).

This script drops UEs uniformly (no association filter), attaches each one
to its strongest cell (ideal handover, 0 dB margin, as in the 3GPP
calibration), and prints both CDFs. Geometry is given twice: with our power
and noise budget (44 dBm over 273 PRB, 9 dB noise figure) and with the
Dense Urban eMBB configuration A budget (41 dBm over 10 MHz, 7 dB noise
figure; arXiv 2205.03278 Table 3), so it can be laid next to the reference
curves (Figures 10 and 11 of that paper).

Gains are per co-polarised antenna pair: the sum of path powers over all
port pairs is divided by (tx ports * rx ports / 2), because with dual
polarisation only half of the port pairs are co-polarised.

Usage::

    python calibrate_geometry.py out.json [--users-per-sector 30] [--seed 27111901]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from oran_scheduler.simulator.phase4_radio_fidelity import BOLTZMANN, RadioFidelity  # noqa: E402
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol  # noqa: E402
from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio  # noqa: E402

QUANTILES = (0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95)


def db(x):
    return 10 * torch.log10(x)


def budget(power_dbm, bandwidth_hz, noise_figure_db):
    """Transmit power and noise per Hz, both in watts."""
    return 10 ** ((power_dbm - 30) / 10) / bandwidth_hz, BOLTZMANN * 290 * 10 ** (noise_figure_db / 10)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--users-per-sector', type=int, default=20)
    ap.add_argument('--seed', type=int, default=27111901)
    ap.add_argument('--device', default='cuda:0')
    opts = ap.parse_args()

    protocol = TemporalProtocol(active_cells=21, users=opts.users_per_sector, injection=6)
    # No association: UEs stay uniformly dropped, as in the 3GPP calibration.
    radio = TemporalRadio(protocol, opts.seed, opts.device,
                          fidelity=RadioFidelity(full_carrier_psd=True, noise_figure_db=9.0))
    pool = int(radio.top.ut_loc.shape[1])
    pairs = radio.tx * radio.rx / 2
    started = time.time()
    gains = torch.stack([radio._wideband_gain(i) for i in range(pool)]) / pairs   # [UE, cells], linear
    indoor = radio.top.in_state.reshape(-1)[:pool].bool().cpu()
    serving = gains.max(1).values
    other = gains.sum(1) - serving

    budgets = {
        'ours_44dBm_273prb_nf9': budget(44, 273 * 12 * 30e3, 9),
        'ref_denseurbanA_41dBm_10MHz_nf7': budget(41, 10e6, 7),
    }
    q = torch.tensor(QUANTILES, dtype=torch.float64)
    result = dict(ues=pool, indoor_fraction=round(float(indoor.double().mean()), 3), quantiles=list(QUANTILES),
                  coupling_gain_db=[round(float(x), 1) for x in torch.quantile(db(serving), q)],
                  seconds=round(time.time() - started, 1), geometry_db={})
    for name, (psd, noise) in budgets.items():
        # Both signal and noise per Hz, so bandwidth cancels.
        sinr = db(psd * serving / (psd * other + noise))
        result['geometry_db'][name] = [round(float(x), 1) for x in torch.quantile(sinr, q)]
    result['interference_limited_share'] = round(float((other * budgets['ours_44dBm_273prb_nf9'][0]
                                                         > budgets['ours_44dBm_273prb_nf9'][1]).double().mean()), 3)
    Path(opts.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
