from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import CandidateAdmissionConfig

if TYPE_CHECKING:
    from .controller import CandidateAdmissionController
    from .types import (
        AdmissionDecision,
        AdmissionVerdict,
        CandidateObservation,
        CandidateTrack,
        CandidateTrackState,
    )

__all__ = [
    "AdmissionDecision",
    "AdmissionVerdict",
    "CandidateAdmissionConfig",
    "CandidateAdmissionController",
    "CandidateObservation",
    "CandidateTrack",
    "CandidateTrackState",
]


def __getattr__(name: str) -> Any:
    if name == "CandidateAdmissionController":
        from .controller import CandidateAdmissionController

        return CandidateAdmissionController
    if name in {
        "AdmissionDecision",
        "AdmissionVerdict",
        "CandidateObservation",
        "CandidateTrack",
        "CandidateTrackState",
    }:
        from . import types as _types

        return getattr(_types, name)
    raise AttributeError(name)
