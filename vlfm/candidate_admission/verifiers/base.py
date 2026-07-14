from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from vlfm.candidate_admission.types import AdmissionVerdict, CandidateObservation, CandidateTrack


@dataclass
class VerifierOutput:
    probability_true: Optional[float]
    verdict: AdmissionVerdict
    reason_codes: List[str]


class CandidateVerifier(ABC):
    def reset(self) -> None:
        return None

    @abstractmethod
    def predict(self, track: CandidateTrack, observation: CandidateObservation) -> VerifierOutput:
        raise NotImplementedError
