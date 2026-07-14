from __future__ import annotations

from vlfm.candidate_admission.config import CandidateVerifierConfig

from .base import CandidateVerifier, VerifierOutput
from ..types import AdmissionVerdict, CandidateObservation, CandidateTrack


class OracleVerifier(CandidateVerifier):
    def __init__(self, mode: str, config: CandidateVerifierConfig) -> None:
        self._mode = mode
        self._cfg = config

    def predict(self, track: CandidateTrack, observation: CandidateObservation) -> VerifierOutput:
        if self._mode == "oracle_frame":
            overlap = observation.oracle_overlap
            if overlap is None or overlap >= float(self._cfg.positive_threshold):
                return VerifierOutput(1.0, AdmissionVerdict.ACCEPT, ["oracle_frame_accept"])
            return VerifierOutput(0.0, AdmissionVerdict.REJECT, ["oracle_frame_reject"])

        overlaps = [obs.oracle_overlap for obs in track.observations if obs.oracle_overlap is not None]
        if any(float(v) >= float(self._cfg.positive_threshold) for v in overlaps):
            return VerifierOutput(1.0, AdmissionVerdict.ACCEPT, ["oracle_track_accept"])
        if len(overlaps) >= int(self._cfg.oracle_min_observations) and all(
            float(v) < float(self._cfg.negative_threshold) for v in overlaps
        ):
            return VerifierOutput(0.0, AdmissionVerdict.REJECT, ["oracle_track_reject"])
        return VerifierOutput(None, AdmissionVerdict.DEFER, ["oracle_track_defer"])
