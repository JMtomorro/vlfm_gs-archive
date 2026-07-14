from __future__ import annotations

import numpy as np

from vlfm.candidate_admission.config import CandidateVerifierConfig

from .base import CandidateVerifier, VerifierOutput
from ..types import AdmissionVerdict, CandidateObservation, CandidateTrack


class RuleBasedVerifier(CandidateVerifier):
    def __init__(self, config: CandidateVerifierConfig) -> None:
        self._cfg = config

    def predict(self, track: CandidateTrack, observation: CandidateObservation) -> VerifierOutput:
        prob = _estimate_probability(track, observation)
        if track.committed and prob <= self._cfg.revoke_threshold and track.observation_count >= self._cfg.min_observations_for_revoke:
            return VerifierOutput(prob, AdmissionVerdict.REVOKE, ["rule_revoke"])
        if prob >= self._cfg.accept_threshold:
            return VerifierOutput(prob, AdmissionVerdict.ACCEPT, ["rule_accept"])
        if prob <= self._cfg.reject_threshold and track.observation_count >= self._cfg.min_observations_for_reject:
            return VerifierOutput(prob, AdmissionVerdict.REJECT, ["rule_reject"])
        return VerifierOutput(prob, AdmissionVerdict.DEFER, ["rule_defer"])


def _estimate_probability(track: CandidateTrack, observation: CandidateObservation) -> float:
    det_conf = float(observation.detector_confidence)
    valid = float(observation.prepared_cloud.depth_valid_ratio)
    within = float(observation.prepared_cloud.within_range_ratio)
    area = float(np.mean(observation.object_mask > 0))
    evidence = np.mean(
        [
            min(max(det_conf, 0.0), 1.0),
            min(max(valid, 0.0), 1.0),
            min(max(within, 0.0), 1.0),
            min(area * 8.0, 1.0),
        ]
    )
    if track.observation_count >= 2:
        evidence = min(1.0, evidence + 0.1)
    return float(evidence)
