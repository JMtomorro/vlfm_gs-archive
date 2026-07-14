from __future__ import annotations

from .base import CandidateVerifier, VerifierOutput
from ..types import AdmissionVerdict, CandidateObservation, CandidateTrack


class PassthroughVerifier(CandidateVerifier):
    def predict(self, track: CandidateTrack, observation: CandidateObservation) -> VerifierOutput:
        return VerifierOutput(
            probability_true=1.0,
            verdict=AdmissionVerdict.ACCEPT,
            reason_codes=["passthrough"],
        )
