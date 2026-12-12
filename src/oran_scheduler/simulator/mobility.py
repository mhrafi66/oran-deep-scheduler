"""UE mobility for the Phase IV temporal world.

UEs move on straight lines at their drop velocity, ``x(t) = x0 + v t`` (height
unchanged), as in 3GPP system-level evaluations with constant-velocity UEs.

Wrap-around: the 21-sector layout is surrounded by six mirror copies. For every
UE and site, Sionna uses the mirror image of the site that is nearest to the UE
("virtual" base-station location). A moved UE gets its virtual locations
recomputed the same way, so a UE that walks out of the central layout simply
sees the mirror images on the other side; positions never need wrapping.

What changes when a UE moves (and what does not) is decided in
``TemporalRadio``: its persistent Sionna model is re-attached at the new
position with the same random seed, so the random large-scale parameters
(shadow fading, delay/angle spreads, LOS draw) keep their values and only the
geometry-dependent parts (distance-dependent path loss, angles, LOS
probability) evolve. This keeps the channel continuous; Sionna 2.0.1 has no
3GPP spatial-consistency procedure that would decorrelate shadowing over tens
of metres, so the shadowing of a link is frozen for the run (noted limitation).
"""
from __future__ import annotations

from dataclasses import replace

import torch

from .topology import TopologyData, subset_topology_ues

TTI_SECONDS = 0.0005


def virtual_bs_locations(mirror_site_loc: torch.Tensor, ut_loc: torch.Tensor,
                         sectors_per_site: int = 3) -> torch.Tensor:
    """Nearest-mirror base-station locations for UEs at ``ut_loc``.

    ``mirror_site_loc`` is [sites, mirrors, 3] (Sionna ``HexGrid.mirror_cell_loc``),
    ``ut_loc`` is [batch, UE, 3]. Returns [batch, sites * sectors, UE, 3], the
    layout of ``TopologyData.bs_virtual_loc``.
    """
    mirrors = mirror_site_loc.to(ut_loc.dtype)
    # [batch, UE, site, mirror]
    dist = (ut_loc[:, :, None, None, :2] - mirrors[None, None, :, :, :2]).norm(dim=-1)
    nearest = dist.argmin(dim=-1)
    sites = torch.arange(mirrors.shape[0], device=ut_loc.device)
    chosen = mirrors[sites[None, None, :], nearest]                 # [batch, UE, site, 3]
    chosen = chosen.repeat_interleave(sectors_per_site, dim=2)      # [batch, UE, BS, 3]
    return chosen.permute(0, 2, 1, 3).contiguous()


def wrap_into_layout(mirror_site_loc: torch.Tensor, ut_loc: torch.Tensor) -> torch.Tensor:
    """Shift positions by whole layout periods until they lie in the central copy.

    The 21-sector layout tiles the plane by the displacements between a site
    and its six mirror images. A UE that walked out of the central copy
    re-enters on the opposite side (wrap-around), which keeps it inside the
    reach of the one ring of mirror sites Sionna provides.
    """
    mirrors = mirror_site_loc.to(ut_loc.dtype)
    shifts = (mirrors[0, :, :2] - mirrors[0, :1, :2])                # [7, 2], shift 0 = none
    centre = mirrors[:, 0, :2].mean(dim=0)
    loc = ut_loc.clone()
    for _ in range(64):
        candidates = loc[..., None, :2] - shifts                     # [..., 7, 2]
        best = (candidates - centre).norm(dim=-1).argmin(dim=-1)
        if bool((best == 0).all()):
            break
        loc[..., :2] = torch.gather(candidates, -2, best[..., None, None].expand(*best.shape, 1, 2))[..., 0, :]
    return loc


def topology_at(topology: TopologyData, seconds: float, ues: torch.Tensor) -> TopologyData:
    """Sub-topology of UEs ``ues`` with positions advanced by ``seconds`` at constant velocity."""
    sub = subset_topology_ues(topology=topology, global_ue_indices=ues)
    loc = sub.ut_loc.clone()
    loc[..., :2] = loc[..., :2] + sub.ut_velocities[..., :2].to(loc.dtype) * seconds
    mirrors = topology.grid.mirror_cell_loc.to(loc.device)
    if seconds:
        loc = wrap_into_layout(mirrors, loc)
    virtual = virtual_bs_locations(mirrors, loc)
    return replace(sub, ut_loc=loc, bs_virtual_loc=virtual.to(sub.bs_virtual_loc.dtype))


def displacement_m(topology: TopologyData, ue: int, seconds: float) -> float:
    """Distance UE ``ue`` travels in ``seconds``."""
    return float(topology.ut_velocities[0, ue, :2].norm()) * seconds


__all__ = ['TTI_SECONDS', 'virtual_bs_locations', 'wrap_into_layout', 'topology_at', 'displacement_m']
