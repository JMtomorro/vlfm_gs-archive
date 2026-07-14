from __future__ import annotations

from typing import Dict, List

import numpy as np

from vlfm.candidate_admission.config import CandidateVerifierConfig
from vlfm.candidate_admission.feature_extractor import CandidateFeatureExtractor, FEATURE_NAMES
from vlfm.candidate_admission.types import AdmissionVerdict, CandidateObservation, CandidateTrack, CandidateTrackState

from .base import CandidateVerifier, VerifierOutput

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - host env may not ship torch
    torch = None
    nn = None


if nn is not None:
    class CandidateMLP(nn.Module):
        def __init__(self, input_dim: int, output_dim: int = 1) -> None:
            super().__init__()
            self.output_dim = int(output_dim)
            self.net = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, self.output_dim),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out = self.net(x)
            if self.output_dim == 1:
                return out.squeeze(-1)
            return out
else:
    class CandidateMLP:  # pragma: no cover - exercised only when torch missing
        def __init__(self, input_dim: int, output_dim: int = 1) -> None:
            raise ImportError("torch is required for CandidateMLP")


class LearnedVerifier(CandidateVerifier):
    def __init__(self, config: CandidateVerifierConfig) -> None:
        if not config.model_path:
            raise ValueError("candidate_admission.verifier.model_path must be set for learned mode")
        if torch is None:
            raise ImportError("torch is required for LearnedVerifier")
        payload = torch.load(config.model_path, map_location="cpu")
        feature_names = list(payload.get("feature_names") or FEATURE_NAMES)
        if not feature_names:
            raise ValueError("Checkpoint must include non-empty feature_names")
        mean = np.asarray(payload.get("mean") or payload.get("normalization_mean"), dtype=np.float32)
        std = np.asarray(payload.get("std") or payload.get("normalization_std"), dtype=np.float32)
        if mean.shape != (len(feature_names),) or std.shape != (len(feature_names),):
            raise ValueError("Checkpoint normalization statistics have invalid shape")
        self._cfg = config
        self._extractor = CandidateFeatureExtractor()
        self._feature_names = feature_names
        self._mean = mean
        self._std = np.where(np.abs(std) < 1e-6, 1.0, std).astype(np.float32)
        self._task_type = str(payload.get("task_type") or ("tristate" if int(payload.get("output_dim", 1)) == 3 else "binary"))
        self._output_dim = 3 if self._task_type == "tristate" else int(payload.get("output_dim", 1) or 1)
        self._model = CandidateMLP(len(self._feature_names), output_dim=self._output_dim)
        self._model.load_state_dict(payload["state_dict"])
        self._model.eval()
        self._negative_evidence_counts: Dict[str, int] = {}

        # Config thresholds remain overrideable, but an empty config inherits checkpoint calibration.
        self._accept_threshold = float(payload.get("accept_threshold", config.accept_threshold))
        self._reject_threshold = float(payload.get("reject_threshold", config.reject_threshold))
        default_revoke_threshold = 0.5 if self._task_type == "tristate" else config.revoke_threshold
        self._revoke_threshold = float(payload.get("revoke_threshold", default_revoke_threshold))

    def reset(self) -> None:
        self._negative_evidence_counts.clear()

    def predict(self, track: CandidateTrack, observation: CandidateObservation) -> VerifierOutput:
        features = self._extractor.extract(track, self._feature_names)
        norm = (features - self._mean) / self._std
        with torch.no_grad():
            arr = np.ascontiguousarray(np.asarray(norm[None, :], dtype=np.float32))
            tensor = torch.tensor(arr, dtype=torch.float32)
            output = self._model(tensor)
            if self._task_type == "tristate":
                class_probabilities = torch.softmax(output, dim=-1)[0]
                accept_probability = float(class_probabilities[0].item())
                defer_probability = float(class_probabilities[1].item())
                reject_probability = float(class_probabilities[2].item())
                predicted_index = int(torch.argmax(class_probabilities).item())
                predicted_verdict = [AdmissionVerdict.ACCEPT, AdmissionVerdict.DEFER, AdmissionVerdict.REJECT][predicted_index]
                accept_ready = (
                    predicted_verdict == AdmissionVerdict.ACCEPT
                    and accept_probability >= self._accept_threshold
                )
                reject_ready = (
                    predicted_verdict == AdmissionVerdict.REJECT
                    and reject_probability >= self._reject_threshold
                )
                if track.state == CandidateTrackState.ACCEPTED:
                    evidence_count = self._update_negative_evidence(track.track_id, reject_probability)
                    if (
                        reject_ready
                        and reject_probability >= self._revoke_threshold
                        and evidence_count >= self._cfg.min_observations_for_revoke
                    ):
                        return VerifierOutput(accept_probability, AdmissionVerdict.REVOKE, ["learned_tristate_revoke"])
                    return VerifierOutput(accept_probability, AdmissionVerdict.ACCEPT, ["learned_tristate_keep"])

                if (
                    accept_ready
                    and track.observation_count >= self._cfg.min_observations_for_accept
                ):
                    self._negative_evidence_counts[track.track_id] = 0
                    return VerifierOutput(accept_probability, AdmissionVerdict.ACCEPT, ["learned_tristate_accept"])
                if (
                    reject_ready
                    and track.observation_count >= self._cfg.min_observations_for_reject
                ):
                    self._negative_evidence_counts[track.track_id] = self._negative_evidence_counts.get(track.track_id, 0) + 1
                    return VerifierOutput(accept_probability, AdmissionVerdict.REJECT, ["learned_tristate_reject"])
                self._update_negative_evidence(track.track_id, reject_probability)
                reasons: List[str] = ["learned_tristate_defer"]
                if predicted_verdict == AdmissionVerdict.ACCEPT and accept_probability < self._accept_threshold:
                    reasons.append("accept_below_threshold")
                elif predicted_verdict == AdmissionVerdict.REJECT and reject_probability < self._reject_threshold:
                    reasons.append("reject_below_threshold")
                elif predicted_verdict == AdmissionVerdict.DEFER:
                    reasons.append(f"defer_prob={defer_probability:.3f}")
                return VerifierOutput(accept_probability, AdmissionVerdict.DEFER, reasons)

            logit = output
            probability = float(torch.sigmoid(logit).item())
        if track.state == CandidateTrackState.ACCEPTED:
            evidence_count = self._update_negative_evidence(track.track_id, probability)
            if (
                probability <= self._revoke_threshold
                and evidence_count >= self._cfg.min_observations_for_revoke
            ):
                return VerifierOutput(probability, AdmissionVerdict.REVOKE, ["learned_revoke"])
            return VerifierOutput(probability, AdmissionVerdict.ACCEPT, ["learned_keep"])

        if (
            probability >= self._accept_threshold
            and track.observation_count >= self._cfg.min_observations_for_accept
        ):
            self._negative_evidence_counts[track.track_id] = 0
            return VerifierOutput(probability, AdmissionVerdict.ACCEPT, ["learned_accept"])
        if (
            probability <= self._reject_threshold
            and track.observation_count >= self._cfg.min_observations_for_reject
        ):
            self._negative_evidence_counts[track.track_id] = self._negative_evidence_counts.get(track.track_id, 0) + 1
            return VerifierOutput(probability, AdmissionVerdict.REJECT, ["learned_reject"])
        self._update_negative_evidence(track.track_id, probability)
        return VerifierOutput(probability, AdmissionVerdict.DEFER, ["learned_defer"])

    def _update_negative_evidence(self, track_id: str, probability: float) -> int:
        if probability <= self._revoke_threshold:
            self._negative_evidence_counts[track_id] = self._negative_evidence_counts.get(track_id, 0) + 1
        else:
            self._negative_evidence_counts[track_id] = 0
        return self._negative_evidence_counts[track_id]
