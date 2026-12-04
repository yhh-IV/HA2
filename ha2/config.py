"""Network configuration and the two environment presets (Table 1).

Delay is given in seconds and execution deviation in km/h. Conversion to
simulator units is done by the environment wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

DecoderType = Literal["iar", "oneshot"]
AdversaryType = Literal["hierarchical", "flat_joint", "independent"]


@dataclass(frozen=True)
class HA2Config:
    # state graph: node = velocity, edge = (conflict type, dp, dtau)
    node_dim: int = 1
    edge_dim: int = 3

    # guidance speed set [km/h]
    guidance_min_kmh: float = 0.0
    guidance_max_kmh: float = 40.0
    guidance_interval_kmh: float = 10.0

    # encoder / advisory decoder
    hidden_dim: int = 64
    num_blocks: int = 2
    dropout: float = 0.0
    decoder: DecoderType = "iar"  # "oneshot" = w/o IAR ablation

    # adversary
    use_adversary: bool = True
    adversary: AdversaryType = "hierarchical"  # "flat_joint" / "independent" = Table 3 ablations
    delay_max: float = 15.0  # s
    noise_max: float = 6.0  # km/h, deviation in [-noise_max, noise_max]
    adv_action_emb_dim: int = 16
    adv_delay_emb_dim: int = 16
    adv_logstd_init: float = -1.0
    adv_logstd_min: float = -1.5
    adv_logstd_max: float = 1.0
    adv_delay_mean_bias_init: float = -1.5

    @property
    def guidance_speeds_kmh(self) -> list[float]:
        n = int(round((self.guidance_max_kmh - self.guidance_min_kmh) / self.guidance_interval_kmh)) + 1
        return [self.guidance_min_kmh + k * self.guidance_interval_kmh for k in range(n)]

    @property
    def num_actions(self) -> int:
        return len(self.guidance_speeds_kmh)

    def with_overrides(self, **kwargs) -> "HA2Config":
        return replace(self, **kwargs)


# OpenTaxi (airport surface)
AIRPORT_SURFACE = HA2Config(
    guidance_min_kmh=0.0,
    guidance_max_kmh=40.0,
    guidance_interval_kmh=10.0,
    delay_max=15.0,
    noise_max=6.0,
)

# Highway-env (roadway)
ROADWAY = HA2Config(
    guidance_min_kmh=0.0,
    guidance_max_kmh=60.0,
    guidance_interval_kmh=5.0,
    delay_max=3.0,
    noise_max=3.0,
)

PRESETS = {"airport": AIRPORT_SURFACE, "roadway": ROADWAY}
