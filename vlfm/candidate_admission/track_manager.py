from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import CandidateTrackingConfig
from .types import CandidateObservation, CandidateTrack, CandidateTrackState, RejectedRegion


@dataclass
class _AssociationCandidate:
    track: CandidateTrack
    score: float


class CandidateTrackManager:
    def __init__(self, config: CandidateTrackingConfig) -> None:
        self.cfg = config
        self._tracks: Dict[str, CandidateTrack] = {}
        self._track_counter = 0
        self._matched_steps: Dict[int, set[str]] = {}
        self._rejected_regions: List[RejectedRegion] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._matched_steps.clear()
        self._rejected_regions.clear()
        self._track_counter = 0

    def associate_or_create(self, observation: CandidateObservation) -> tuple[CandidateTrack, bool]:
        blocked = self._find_blocking_region(observation)
        if blocked is not None:
            track = self._create_track(observation)
            track.reason_codes.append(f"blocked_region:{blocked.reason}")
            return track, True

        best: Optional[_AssociationCandidate] = None
        matched_ids = self._matched_steps.setdefault(observation.step_id, set())
        for track in self._tracks.values():
            if track.track_id in matched_ids:
                continue
            if track.target_class != observation.target_class:
                continue
            if track.state in {CandidateTrackState.REJECTED, CandidateTrackState.REVOKED, CandidateTrackState.EXPIRED}:
                continue
            step_gap = observation.step_id - track.last_seen_step
            if step_gap > self.cfg.max_track_age_steps:
                continue
            distance = np.linalg.norm(observation.prepared_cloud.centroid_xyz[:2] - track.centroid_xyz[:2])
            if distance > self.cfg.match_distance_m or distance >= self.cfg.hard_separation_m:
                continue
            extent_scale = max(
                np.linalg.norm(track.extent_history[-1][:2]) if track.extent_history else 0.2,
                0.2,
            )
            extent_delta = (
                np.linalg.norm(observation.prepared_cloud.extent_xyz - track.extent_history[-1])
                if track.extent_history
                else 0.0
            )
            score = distance / extent_scale + 0.05 * step_gap + 0.20 * extent_delta
            if best is None or score < best.score:
                best = _AssociationCandidate(track=track, score=score)

        if best is not None:
            matched_ids.add(best.track.track_id)
            return best.track, False

        track = self._create_track(observation)
        matched_ids.add(track.track_id)
        return track, True

    def update_track(self, track: CandidateTrack, observation: CandidateObservation) -> None:
        track.observation_count += 1
        track.last_seen_step = observation.step_id
        track.centroid_history.append(observation.prepared_cloud.centroid_xyz.copy())
        track.extent_history.append(observation.prepared_cloud.extent_xyz.copy())
        track.detector_history.append(float(observation.detector_confidence))
        track.mask_area_history.append(float(np.mean(observation.object_mask > 0)))
        track.depth_valid_history.append(observation.prepared_cloud.depth_valid_ratio)
        track.yaw_history.append(observation.camera_yaw)
        track.observations.append(observation)
        if not track.committed:
            track.buffered_clouds.append(observation.prepared_cloud)
            if len(track.buffered_clouds) > self.cfg.max_observations:
                track.buffered_clouds = track.buffered_clouds[-self.cfg.max_observations :]
        centroids = np.asarray(track.centroid_history)
        track.centroid_xyz = np.median(centroids, axis=0)

    def expire_stale(self, step_id: int) -> list[str]:
        expired: list[str] = []
        self._matched_steps = {k: v for k, v in self._matched_steps.items() if k >= step_id - 1}
        self._rejected_regions = [region for region in self._rejected_regions if step_id <= region.valid_until_step]
        for track in self._tracks.values():
            if track.state in {CandidateTrackState.ACCEPTED, CandidateTrackState.REJECTED, CandidateTrackState.REVOKED}:
                continue
            if step_id - track.last_seen_step > self.cfg.max_track_age_steps:
                track.state = CandidateTrackState.EXPIRED
                expired.append(track.track_id)
        return expired

    def mark_rejected(self, track: CandidateTrack, step_id: int) -> None:
        track.state = CandidateTrackState.REJECTED
        self._rejected_regions.append(
            RejectedRegion(
                target_class=track.target_class,
                centroid_xyz=track.centroid_xyz.copy(),
                valid_until_step=step_id + self.cfg.rejected_cooldown_steps,
                last_yaw=track.yaw_history[-1] if track.yaw_history else 0.0,
                detector_confidence=track.detector_history[-1] if track.detector_history else 0.0,
                reason="rejected",
            )
        )

    def mark_revoked(self, track: CandidateTrack, step_id: int) -> None:
        track.state = CandidateTrackState.REVOKED
        track.revoke_step = step_id

    def get_accepted(self, target_class: str) -> list[CandidateTrack]:
        return [
            track
            for track in self._tracks.values()
            if track.target_class == target_class and track.state == CandidateTrackState.ACCEPTED
        ]

    def get_track(self, track_id: str) -> CandidateTrack | None:
        return self._tracks.get(track_id)

    def all_tracks(self) -> list[CandidateTrack]:
        return list(self._tracks.values())

    def _create_track(self, observation: CandidateObservation) -> CandidateTrack:
        self._track_counter += 1
        track = CandidateTrack(
            track_id=f"track_{self._track_counter:05d}",
            target_class=observation.target_class,
            state=CandidateTrackState.PROVISIONAL,
            first_seen_step=observation.step_id,
            last_seen_step=observation.step_id,
        )
        self._tracks[track.track_id] = track
        return track

    def _find_blocking_region(self, observation: CandidateObservation) -> RejectedRegion | None:
        for region in self._rejected_regions:
            if region.target_class != observation.target_class:
                continue
            if observation.step_id > region.valid_until_step:
                continue
            distance = np.linalg.norm(observation.prepared_cloud.centroid_xyz[:2] - region.centroid_xyz[:2])
            if distance > self.cfg.rejected_region_radius_m:
                continue
            yaw_delta = abs(_wrap_degrees(observation.camera_yaw - region.last_yaw))
            conf_gain = observation.detector_confidence - region.detector_confidence
            if yaw_delta >= self.cfg.reopen_yaw_delta_deg or conf_gain >= self.cfg.reopen_confidence_delta:
                continue
            return region
        return None


def _wrap_degrees(delta: float) -> float:
    wrapped = (np.rad2deg(delta) + 180.0) % 360.0 - 180.0
    return float(abs(wrapped))
