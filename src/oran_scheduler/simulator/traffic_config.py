"""Dependency-free traffic configuration, re-exported by traffic.py."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class FTP3TrafficConfig:
    """
    FTP Model 3 traffic parameters.

    PAPER-SPECIFIED:
        packet/file size and arrival rate depend on
        training vs evaluation configuration.

    3GPP FTP3:
        arrivals for a UE follow a Poisson process.

    OPEN-REPRODUCTION INPUT:
        tti_duration_s is supplied explicitly rather
        than silently assuming a particular simulator
        TTI implementation.
    """

    packet_size_bytes: int

    packet_arrival_rate_per_s: float

    tti_duration_s: float

    def __post_init__(self) -> None:
        if self.packet_size_bytes <= 0:
            raise ValueError(
                "packet_size_bytes must be positive."
            )

        if (
            not math.isfinite(
                self.packet_arrival_rate_per_s
            )
            or self.packet_arrival_rate_per_s < 0.0
        ):
            raise ValueError(
                "packet_arrival_rate_per_s must be "
                "non-negative and finite."
            )

        if (
            not math.isfinite(
                self.tti_duration_s
            )
            or self.tti_duration_s <= 0.0
        ):
            raise ValueError(
                "tti_duration_s must be positive "
                "and finite."
            )

    @property
    def packet_size_bits(
        self,
    ) -> float:
        return float(
            self.packet_size_bytes * 8
        )

    @property
    def expected_packets_per_tti(
        self,
    ) -> float:
        return (
            self.packet_arrival_rate_per_s
            * self.tti_duration_s
        )
