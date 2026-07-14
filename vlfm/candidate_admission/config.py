from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CandidateTrackingConfig:
    match_distance_m: float = 0.75
    hard_separation_m: float = 1.20
    max_track_age_steps: int = 15
    max_observations: int = 5
    max_defer_steps: int = 5
    rejected_cooldown_steps: int = 30
    rejected_region_radius_m: float = 0.50
    reopen_yaw_delta_deg: float = 45.0
    reopen_confidence_delta: float = 0.15


@dataclass
class CandidateVerifierConfig:
    model_path: str = ""
    accept_threshold: float = 0.90
    reject_threshold: float = 0.05
    revoke_threshold: float = 0.15
    min_observations_for_accept: int = 1
    min_observations_for_reject: int = 2
    min_observations_for_revoke: int = 2
    fallback_accept_after_timeout: bool = True
    positive_threshold: float = 0.01
    negative_threshold: float = 0.01
    oracle_min_observations: int = 2


@dataclass
class CandidateLoggingConfig:
    enabled: bool = True
    save_rgb_crops: bool = False
    save_depth_crops: bool = False
    output_dir: str = "eval_logs/candidate_admission"


@dataclass
class CandidateAdmissionConfig:
    enabled: bool = False
    mode: str = "passthrough"
    detector_backend: str = "auto"
    tracking: CandidateTrackingConfig = field(default_factory=CandidateTrackingConfig)
    verifier: CandidateVerifierConfig = field(default_factory=CandidateVerifierConfig)
    logging: CandidateLoggingConfig = field(default_factory=CandidateLoggingConfig)

    @classmethod
    def from_config(cls, config: Any) -> "CandidateAdmissionConfig":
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
        if not isinstance(data, dict):
            data = {}

        tracking = CandidateTrackingConfig(**_filter_dataclass_kwargs(CandidateTrackingConfig, data.get("tracking", {})))
        verifier = CandidateVerifierConfig(**_filter_dataclass_kwargs(CandidateVerifierConfig, data.get("verifier", {})))
        logging = CandidateLoggingConfig(**_filter_dataclass_kwargs(CandidateLoggingConfig, data.get("logging", {})))

        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        base = {k: v for k, v in data.items() if k in allowed and k not in {"tracking", "verifier", "logging"}}
        cfg = cls(**base, tracking=tracking, verifier=verifier, logging=logging)
        valid_modes = {"passthrough", "oracle_frame", "oracle_track", "rule", "learned"}
        if cfg.mode not in valid_modes:
            raise ValueError(f"Unknown candidate admission mode: {cfg.mode}")
        return cfg


def _filter_dataclass_kwargs(dataclass_type: Any, data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    allowed = {f.name for f in dataclass_type.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return {k: v for k, v in data.items() if k in allowed}
