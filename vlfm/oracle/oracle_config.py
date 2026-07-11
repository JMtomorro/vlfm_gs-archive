"""Oracle runtime config helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class OracleConfig:
    enabled: bool = False
    type: str = "off"
    deterministic_resume_action: str = "turn_left"
    max_consecutive_blocked_stop: int = 3
    episode_step_budget: int = 0
    keep_semantic_sensor: bool = False
    candidate_mask_overlap_threshold: float = 0.01
    last_meter_trigger_distance: float = 1.0
    frontier_lambda_cost: float = 0.25

    @classmethod
    def from_config(cls, config: Any) -> "OracleConfig":
        if config is None:
            return cls()
        if isinstance(config, dict):
            data = dict(config)
        else:
            try:
                from omegaconf import OmegaConf

                data = OmegaConf.to_container(config, resolve=True)  # type: ignore[arg-type]
            except Exception:
                data = {}
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in allowed})
