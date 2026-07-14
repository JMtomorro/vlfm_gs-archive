from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional

import numpy as np

from vlfm.mapping.object_point_cloud_map import PreparedObjectCloud


class AdmissionVerdict(str, Enum):
    ACCEPT = "accept"
    DEFER = "defer"
    REJECT = "reject"
    REVOKE = "revoke"


class CandidateTrackState(str, Enum):
    PROVISIONAL = "provisional"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    REVOKED = "revoked"
    EXPIRED = "expired"


@dataclass
class CandidateObservation:
    step_id: int
    target_class: str
    bbox_xyxy: np.ndarray
    detector_confidence: float
    detector_phrase: str
    object_mask: np.ndarray
    rgb_crop: Optional[np.ndarray]
    prepared_cloud: PreparedObjectCloud
    robot_xy: np.ndarray
    camera_yaw: float
    oracle_overlap: Optional[float] = None


@dataclass
class CandidateTrack:
    track_id: str
    target_class: str
    state: CandidateTrackState
    first_seen_step: int
    last_seen_step: int
    observation_count: int = 0
    centroid_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    centroid_history: List[np.ndarray] = field(default_factory=list)
    extent_history: List[np.ndarray] = field(default_factory=list)
    detector_history: List[float] = field(default_factory=list)
    mask_area_history: List[float] = field(default_factory=list)
    depth_valid_history: List[float] = field(default_factory=list)
    yaw_history: List[float] = field(default_factory=list)
    observations: Deque[CandidateObservation] = field(default_factory=lambda: deque(maxlen=5))
    buffered_clouds: List[PreparedObjectCloud] = field(default_factory=list)
    probability_true: Optional[float] = None
    reason_codes: List[str] = field(default_factory=list)
    committed: bool = False
    commit_step: Optional[int] = None
    revoke_step: Optional[int] = None


@dataclass
class AdmissionDecision:
    track_id: str
    verdict: AdmissionVerdict
    probability_true: Optional[float]
    reason_codes: List[str]
    clouds_to_commit: List[PreparedObjectCloud] = field(default_factory=list)


@dataclass
class RejectedRegion:
    target_class: str
    centroid_xyz: np.ndarray
    valid_until_step: int
    last_yaw: float
    detector_confidence: float
    reason: str
