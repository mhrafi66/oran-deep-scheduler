"""X must compare actual EDF packet counts, not Boolean presence."""
from dataclasses import replace
import pytest
import torch

from test_physical_bridge import context
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.x_actor import x_public_aux_from_state
from oran_scheduler.simulator.phase4_packet_world import (
    PublicPacket, PublicFlow, PublicCellObservation,
)


def test_x_public_multi_packet_count_and_mismatch():
    opts = context(available=3)
    full = opts["state"].tensors
    mask = full.packet_valid.clone()
    mask[0, 1] = True
    full = replace(full, packet_valid=mask)
    obs = from_phase4(full, (0, 2, 5))

    flows = []
    for u in (0, 2, 5):
        sizes = (64, 32) if u == 0 else (64,)
        packets = tuple(
            PublicPacket(10*u+j, "critical", size, 0, size, 0,
                         j, 4+j, False)
            for j, size in enumerate(sizes)
        )
        total = sum(sizes)
        flows.append(
            PublicFlow(u, "critical", 1, total, total, 0, packets)
        )

    public = PublicCellObservation(
        2, tuple(flows), (),
        sum(f.backlog_bytes for f in flows), ()
    )
    state = replace(opts["state"], tensors=full, packets=public)
    rates = torch.zeros(40, 18)

    aux = x_public_aux_from_state(
        state=state, obs=obs, reported_rates=rates,
        rate_source="published:regression"
    )
    assert aux.raw_prefix_bytes[0, :4].tolist() == [
        64., 96., 0., 0.
    ]

    bad_mask = mask.clone()
    bad_mask[0, 1] = False
    bad_obs = from_phase4(
        replace(full, packet_valid=bad_mask), (0, 2, 5)
    )
    with pytest.raises(ValueError, match="EDF"):
        x_public_aux_from_state(
            state=state, obs=bad_obs, reported_rates=rates,
            rate_source="published:regression"
        )
