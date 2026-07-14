from __future__ import annotations

from typing import Optional

from .config import CandidateAdmissionConfig
from .track_manager import CandidateTrackManager
from .types import AdmissionDecision, AdmissionVerdict, CandidateObservation, CandidateTrack, CandidateTrackState
from .verifiers.base import CandidateVerifier


class CandidateAdmissionController:
    def __init__(self, config: CandidateAdmissionConfig, verifier: CandidateVerifier) -> None:
        self.cfg = config
        self.verifier = verifier
        self.track_manager = CandidateTrackManager(config.tracking)
        self._active_track_id: Optional[str] = None

    @property
    def active_track_id(self) -> Optional[str]:
        return self._active_track_id

    def reset(self) -> None:
        self.track_manager.reset()
        self._active_track_id = None
        self.verifier.reset()

    def observe(self, observation: CandidateObservation) -> AdmissionDecision:
        self.track_manager.expire_stale(observation.step_id)
        track, _created = self.track_manager.associate_or_create(observation)
        self.track_manager.update_track(track, observation)

        output = self.verifier.predict(track, observation)
        track.probability_true = output.probability_true
        track.reason_codes = list(output.reason_codes)

        if output.verdict == AdmissionVerdict.ACCEPT:
            return self._accept(track, observation.step_id)
        if output.verdict == AdmissionVerdict.REJECT:
            return self._reject(track, observation.step_id)
        if output.verdict == AdmissionVerdict.REVOKE:
            return self._revoke(track, observation.step_id)
        return self._defer_or_timeout(track, observation.step_id)

    def get_active_track(self, target_class: str) -> CandidateTrack | None:
        if self._active_track_id is None:
            return None
        track = self.track_manager.get_track(self._active_track_id)
        if track is None or track.target_class != target_class or track.state != CandidateTrackState.ACCEPTED:
            return None
        return track

    def _accept(self, track: CandidateTrack, step_id: int) -> AdmissionDecision:
        track.state = CandidateTrackState.ACCEPTED
        track.commit_step = step_id if track.commit_step is None else track.commit_step
        clouds = list(track.buffered_clouds) if not track.committed else [track.observations[-1].prepared_cloud]
        track.buffered_clouds = []
        track.committed = True
        self._active_track_id = track.track_id
        return AdmissionDecision(
            track_id=track.track_id,
            verdict=AdmissionVerdict.ACCEPT,
            probability_true=track.probability_true,
            reason_codes=list(track.reason_codes),
            clouds_to_commit=clouds,
        )

    def _reject(self, track: CandidateTrack, step_id: int) -> AdmissionDecision:
        self.track_manager.mark_rejected(track, step_id)
        return AdmissionDecision(
            track_id=track.track_id,
            verdict=AdmissionVerdict.REJECT,
            probability_true=track.probability_true,
            reason_codes=list(track.reason_codes),
        )

    def _revoke(self, track: CandidateTrack, step_id: int) -> AdmissionDecision:
        self.track_manager.mark_revoked(track, step_id)
        if self._active_track_id == track.track_id:
            self._active_track_id = None
        return AdmissionDecision(
            track_id=track.track_id,
            verdict=AdmissionVerdict.REVOKE,
            probability_true=track.probability_true,
            reason_codes=list(track.reason_codes),
        )

    def _defer_or_timeout(self, track: CandidateTrack, step_id: int) -> AdmissionDecision:
        if (
            self.cfg.verifier.fallback_accept_after_timeout
            and track.observation_count >= self.cfg.tracking.max_defer_steps
            and not track.committed
        ):
            track.reason_codes = list(track.reason_codes) + ["fallback_accept_after_timeout"]
            return self._accept(track, step_id)
        return AdmissionDecision(
            track_id=track.track_id,
            verdict=AdmissionVerdict.DEFER,
            probability_true=track.probability_true,
            reason_codes=list(track.reason_codes),
        )
