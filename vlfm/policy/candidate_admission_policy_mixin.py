from __future__ import annotations

from typing import Any, Dict

import numpy as np

from vlfm.aware.diagnosis_mixin import Phase0DiagnosisMixin
from vlfm.candidate_admission.config import CandidateAdmissionConfig
from vlfm.candidate_admission.controller import CandidateAdmissionController
from vlfm.candidate_admission.types import AdmissionDecision, AdmissionVerdict, CandidateObservation
from vlfm.candidate_admission.verifiers.learned import LearnedVerifier
from vlfm.candidate_admission.verifiers.oracle import OracleVerifier
from vlfm.candidate_admission.verifiers.passthrough import PassthroughVerifier
from vlfm.candidate_admission.verifiers.rule_based import RuleBasedVerifier


class CandidateAdmissionPolicyMixin(Phase0DiagnosisMixin):
    def __init__(
        self,
        candidate_admission_config: Any = None,
        phase0_config: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._candidate_cfg = CandidateAdmissionConfig.from_config(candidate_admission_config)
        self._candidate_admission_enabled = self._candidate_cfg.enabled
        self._candidate_controller = CandidateAdmissionController(
            self._candidate_cfg,
            verifier=_build_verifier(self._candidate_cfg),
        )
        self._candidate_info: Dict[str, Any] = {}
        self._candidate_summary: Dict[str, Any] = {}
        super().__init__(phase0_config=phase0_config, *args, **kwargs)

    def _reset(self) -> None:
        super()._reset()
        self._candidate_controller.reset()
        self._candidate_info = {}
        self._candidate_summary = {
            "candidate_track_count": 0,
            "accepted_track_count": 0,
            "rejected_track_count": 0,
            "revoked_track_count": 0,
            "deferred_observation_count": 0,
            "timeout_fallback_accept_count": 0,
            "first_candidate_step": None,
            "first_accept_step": None,
            "first_revoke_step": None,
            "candidate_navigation_hijack_count": 0,
        }

    def _candidate_admission_is_enabled(self) -> bool:
        return bool(self._candidate_admission_enabled)

    def _candidate_navigation_hijack_enabled(self) -> bool:
        # Gate 2 passthrough is intended to preserve legacy navigation behavior while
        # still emitting candidate-tracking artifacts.
        return self._candidate_cfg.mode != "passthrough"

    def _candidate_build_observation(
        self,
        *,
        bbox_xyxy: np.ndarray,
        detector_confidence: float,
        detector_phrase: str,
        object_mask: np.ndarray,
        prepared: Any,
        rgb: np.ndarray,
    ) -> CandidateObservation:
        return CandidateObservation(
            step_id=max(int(getattr(self, "_num_steps", 0)), 0),
            target_class=str(getattr(self, "_target_object", "")),
            bbox_xyxy=np.asarray(bbox_xyxy, dtype=np.float64),
            detector_confidence=float(detector_confidence),
            detector_phrase=str(detector_phrase),
            object_mask=np.asarray(object_mask),
            rgb_crop=None,
            prepared_cloud=prepared,
            robot_xy=np.asarray(self._observations_cache["robot_xy"], dtype=np.float64),
            camera_yaw=float(self._observations_cache["robot_heading"]),
            oracle_overlap=self._oracle_candidate_mask_overlap(object_mask),
        )

    def _candidate_process_observation(self, observation: CandidateObservation) -> AdmissionDecision:
        decision = self._candidate_controller.observe(observation)
        track = self._candidate_controller.track_manager.get_track(decision.track_id)
        if self._candidate_summary.get("first_candidate_step") is None:
            self._candidate_summary["first_candidate_step"] = observation.step_id
        if track is not None:
            self._candidate_summary["candidate_track_count"] = len(self._candidate_controller.track_manager.all_tracks())
            accepted = sum(t.state.value == "accepted" for t in self._candidate_controller.track_manager.all_tracks())
            rejected = sum(t.state.value == "rejected" for t in self._candidate_controller.track_manager.all_tracks())
            revoked = sum(t.state.value == "revoked" for t in self._candidate_controller.track_manager.all_tracks())
            self._candidate_summary["accepted_track_count"] = accepted
            self._candidate_summary["rejected_track_count"] = rejected
            self._candidate_summary["revoked_track_count"] = revoked
        self._candidate_info = {
            "enabled": True,
            "mode": self._candidate_cfg.mode,
            "track_id": decision.track_id,
            "verdict": decision.verdict.value,
            "probability_true": decision.probability_true,
            "reason_codes": list(decision.reason_codes),
        }
        if decision.verdict == AdmissionVerdict.DEFER:
            self._candidate_summary["deferred_observation_count"] += 1
        if "fallback_accept_after_timeout" in decision.reason_codes:
            self._candidate_summary["timeout_fallback_accept_count"] += 1
        if decision.verdict == AdmissionVerdict.ACCEPT and self._candidate_summary.get("first_accept_step") is None:
            self._candidate_summary["first_accept_step"] = observation.step_id
        if decision.verdict == AdmissionVerdict.REVOKE and self._candidate_summary.get("first_revoke_step") is None:
            self._candidate_summary["first_revoke_step"] = observation.step_id
        if track is not None and self._phase0_collector is not None:
            yaw_bins = len({int(np.rad2deg(yaw) // 30) for yaw in track.yaw_history}) if track.yaw_history else 0
            centroid_drift = 0.0
            if len(track.centroid_history) >= 2:
                centroid_drift = float(np.linalg.norm(track.centroid_history[-1][:2] - track.centroid_history[0][:2]))
            self._phase0_collector.record_target_candidate(
                step_id=observation.step_id,
                target_category=str(getattr(self, "_target_object", "")).split("|")[0],
                detector_confidence=float(observation.detector_confidence),
                bbox_xyxy=observation.bbox_xyxy.astype(float).tolist(),
                track_id=track.track_id,
                track_state=track.state.value,
                verdict=decision.verdict.value,
                probability_true=decision.probability_true,
                reason_codes=list(decision.reason_codes),
                mask_area=float(np.mean(observation.object_mask > 0)),
                depth_valid_ratio=observation.prepared_cloud.depth_valid_ratio,
                estimated_centroid=observation.prepared_cloud.centroid_xyz.astype(float).tolist(),
                extent_xyz=observation.prepared_cloud.extent_xyz.astype(float).tolist(),
                point_count=observation.prepared_cloud.point_count,
                camera_distance=observation.prepared_cloud.camera_distance,
                observation_count=track.observation_count,
                centroid_drift=centroid_drift,
                detector_mean=float(np.mean(track.detector_history)) if track.detector_history else None,
                detector_std=float(np.std(track.detector_history)) if track.detector_history else None,
                distinct_yaw_bins=yaw_bins,
                candidate_committed=track.committed,
                candidate_revoked=track.state.value == "revoked",
                gt_semantic_match=(observation.oracle_overlap or 0.0) > 0.0 if observation.oracle_overlap is not None else None,
                gt_semantic_overlap=observation.oracle_overlap,
            )
            lifecycle_event = {
                AdmissionVerdict.ACCEPT: "candidate_accepted",
                AdmissionVerdict.DEFER: "candidate_deferred",
                AdmissionVerdict.REJECT: "candidate_rejected",
                AdmissionVerdict.REVOKE: "candidate_revoked",
            }[decision.verdict]
            self._phase0_collector.record_candidate_lifecycle(
                step_id=observation.step_id,
                event_type=lifecycle_event,
                track_id=track.track_id,
                target_category=str(getattr(self, "_target_object", "")).split("|")[0],
                details={
                    "probability_true": decision.probability_true,
                    "reason_codes": list(decision.reason_codes),
                    "observation_count": track.observation_count,
                },
            )
        return decision

    def _candidate_commit(self, target_class: str, decision: AdmissionDecision) -> None:
        for prepared in decision.clouds_to_commit:
            self._object_map.commit_observation(target_class, decision.track_id, prepared)
        if self._phase0_collector is not None:
            self._phase0_collector.record_candidate_lifecycle(
                step_id=max(int(getattr(self, "_num_steps", 0)), 0),
                event_type="candidate_committed_to_map",
                track_id=decision.track_id,
                target_category=str(target_class).split("|")[0],
                details={"num_clouds": len(decision.clouds_to_commit)},
            )

    def _candidate_revoke(self, target_class: str, decision: AdmissionDecision) -> None:
        self._object_map.remove_track(target_class, decision.track_id)
        self._object_map.last_target_coord = None
        try:
            self._pointnav_policy.reset()
        except Exception:
            pass
        self._last_goal = np.zeros(2)
        self._called_stop = False
        if self._phase0_collector is not None:
            self._phase0_collector.record_candidate_lifecycle(
                step_id=max(int(getattr(self, "_num_steps", 0)), 0),
                event_type="candidate_removed_from_map",
                track_id=decision.track_id,
                target_category=str(target_class).split("|")[0],
                details={"reason_codes": list(decision.reason_codes)},
            )

    def _get_target_object_location(self, position: np.ndarray) -> np.ndarray | None:
        if not self._candidate_admission_is_enabled():
            return super()._get_target_object_location(position)  # type: ignore[misc]
        if not self._candidate_navigation_hijack_enabled():
            return super()._get_target_object_location(position)  # type: ignore[misc]
        active_track = self._candidate_controller.get_active_track(self._target_object)
        if active_track is not None and self._object_map.has_track(self._target_object, active_track.track_id):
            self._candidate_summary["candidate_navigation_hijack_count"] += 1
            return self._object_map.get_best_track_object(self._target_object, active_track.track_id, position)
        return super()._get_target_object_location(position)  # type: ignore[misc]

    def _get_policy_info(self, detections: Any) -> Dict[str, Any]:
        info = super()._get_policy_info(detections)  # type: ignore[misc]
        if self._candidate_info:
            info["candidate_admission"] = dict(self._candidate_info)
            info["active_candidate_track"] = self._candidate_controller.active_track_id
            info["candidate_admission_summary"] = dict(self._candidate_summary)
        return info


def _build_verifier(config: CandidateAdmissionConfig) -> Any:
    if config.mode == "passthrough":
        return PassthroughVerifier()
    if config.mode in {"oracle_frame", "oracle_track"}:
        return OracleVerifier(config.mode, config.verifier)
    if config.mode == "rule":
        return RuleBasedVerifier(config.verifier)
    if config.mode == "learned":
        return LearnedVerifier(config.verifier)
    raise ValueError(f"Unsupported candidate admission mode: {config.mode}")
