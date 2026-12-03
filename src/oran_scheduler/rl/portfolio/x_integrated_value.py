"""The native X full-network prefix critic emits values in physical-return units."""
import torch
from .network_models import FullPoolNetworkValue


class XPhysicalPrefixValue(FullPoolNetworkValue):
    """Retain the conditioned full-pool representation and X's zero cold prior."""
    scale = 1024.0

    def __init__(self):
        super().__init__(conditioned=True)
        self.reset_value_heads()

    @torch.no_grad()
    def reset_value_heads(self):
        for head in (self.reward, self.ue_cost, self.classes):
            head[-1].weight.zero_()
            head[-1].bias.zero_()

    def forward(self, frame, prefix):
        return super().forward(frame, prefix) / self.scale
