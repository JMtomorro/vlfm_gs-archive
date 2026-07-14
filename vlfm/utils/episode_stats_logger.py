# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.
# Extended for AWARE-VLFM Phase 0 diagnosis.

import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from frontier_exploration.utils.general_utils import xyz_to_habitat

from vlfm.utils.geometry_utils import transform_points
from vlfm.utils.habitat_visualizer import sim_xy_to_grid_xy
from vlfm.utils.log_saver import log_episode

# AWARE Phase 0 route mapping (see Logs/0709_创新方案4.md §21)
AWARE_ROUTE_A_CAUSES = {
    "false_positive",
    "bad_stop_true_positive",
    "timeout_true_positive",
}
AWARE_ROUTE_B_CAUSES = {
    "never_saw_target_did_not_travel_stairs_feasible",
}
AWARE_ROUTE_C_CAUSES = {
    "never_saw_target_did_not_travel_stairs_likely_infeasible",
}

_JSON_SKIP_KEYS = {
    "annotated_rgb",
    "annotated_depth",
    "top_down_map",
    "render_below_images",
    "rgb",
    "depth",
}

_DROP = object()


def log_episode_stats(episode_id: int, scene_id: str, infos: Dict) -> str:
    """Log episode stats to the console and optional JSON dirs.

    Failure cause is computed first and always returned, even if JSON I/O fails.
    (Previously a JSON serialization error was swallowed by the trainer as "Unknown".)
    """
    scene = os.path.basename(scene_id).split(".")[0]
    if infos["success"] == 1:
        failure_cause = "did_not_fail"
    else:
        failure_cause = determine_failure_cause(infos)
        print(f"Episode {episode_id} in scene {scene} failed due to '{failure_cause}'.")

    phase0_summary = extract_phase0_summary(infos)
    diagnosis_events = extract_diagnosis_events(infos)
    candidate_summary = extract_candidate_summary(infos)
    aware_route = suggest_aware_route(failure_cause, phase0_summary)

    if phase0_summary:
        print(
            f"[Phase0] ep={episode_id} frontier_switches={phase0_summary.get('frontier_switch_count')} "
            f"mean_margin={phase0_summary.get('mean_top_margin')} "
            f"suggested_route={aware_route}"
        )

    try:
        if "ZSOS_LOG_DIR" in os.environ:
            infos_no_map = {k: v for k, v in infos.items() if k not in _JSON_SKIP_KEYS}
            data = {
                "failure_cause": failure_cause,
                "aware_suggested_route": aware_route,
                **remove_numpy_arrays(infos_no_map),
            }
            if phase0_summary:
                data["phase0_diagnosis"] = phase0_summary
            if diagnosis_events:
                data["diagnosis_events"] = diagnosis_events
            if candidate_summary:
                data["candidate_admission_summary"] = candidate_summary
            log_episode(episode_id, scene, data)

        phase0_log_dir = os.environ.get("PHASE0_LOG_DIR") or (
            os.environ.get("ZSOS_LOG_DIR") if phase0_summary else None
        )
        if phase0_log_dir and phase0_summary:
            _write_phase0_json(episode_id, scene, failure_cause, aware_route, phase0_summary, infos)
    except Exception as exc:
        print(f"[episode_stats_logger] JSON log failed for ep={episode_id}: {type(exc).__name__}: {exc}")

    return failure_cause


def extract_phase0_summary(infos: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    summary = infos.get("phase0_diagnosis")
    if isinstance(summary, dict) and summary:
        return summary
    return None


def extract_diagnosis_events(infos: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    events = infos.get("diagnosis_events")
    if isinstance(events, list) and events:
        return remove_numpy_arrays(events)
    return None


def extract_candidate_summary(infos: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    summary = infos.get("candidate_admission_summary")
    if isinstance(summary, dict) and summary:
        return remove_numpy_arrays(summary)
    return None


def suggest_aware_route(failure_cause: str, phase0_summary: Optional[Dict[str, Any]]) -> str:
    """Suggest AWARE MVP route from failure cause and optional phase0 metrics."""
    if failure_cause in AWARE_ROUTE_A_CAUSES:
        return "route_a_target_commitment"
    if failure_cause in AWARE_ROUTE_B_CAUSES:
        return "route_b_frontier_priority"
    if failure_cause in AWARE_ROUTE_C_CAUSES:
        return "route_c_progress_commitment"
    if failure_cause == "false_negative":
        return "route_a_or_detection"
    if phase0_summary:
        switches = int(phase0_summary.get("frontier_switch_count") or 0)
        low_margin_ratio = float(phase0_summary.get("low_margin_step_ratio") or 0.0)
        if switches >= 8 or low_margin_ratio >= 0.4:
            return "route_b_frontier_priority"
        if int(phase0_summary.get("cyclic_suppressed_count") or 0) >= 3:
            return "route_c_progress_commitment"
    return "undetermined"


def _write_phase0_json(
    episode_id: int,
    scene: str,
    failure_cause: str,
    aware_route: str,
    phase0_summary: Dict[str, Any],
    infos: Dict[str, Any],
) -> None:
    log_dir = os.environ.get("PHASE0_LOG_DIR") or os.environ.get("ZSOS_LOG_DIR", "eval_logs/phase0_json")
    os.makedirs(log_dir, exist_ok=True)
    payload = {
        "episode_id": episode_id,
        "scene_id": scene,
        "failure_cause": failure_cause,
        "aware_suggested_route": aware_route,
        "success": infos.get("success"),
        "spl": infos.get("spl"),
        "target_object": infos.get("target_object"),
        "target_detected": infos.get("target_detected"),
        "phase0_diagnosis": phase0_summary,
    }
    path = os.path.join(log_dir, f"phase0_{episode_id}_{scene}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def aggregate_failure_causes(causes: List[str]) -> Dict[str, Any]:
    """Aggregate failure cause counts for offline analysis."""
    counter = Counter(causes)
    total = sum(counter.values())
    failed = total - counter.get("did_not_fail", 0)
    return {
        "total_episodes": total,
        "failed_episodes": failed,
        "counts": dict(counter),
        "percentages": {k: (v / total * 100.0) if total else 0.0 for k, v in counter.items()},
        "route_a_share_of_failures": sum(counter.get(c, 0) for c in AWARE_ROUTE_A_CAUSES) / failed * 100.0
        if failed
        else 0.0,
    }


def determine_failure_cause(infos: Dict) -> str:
    """Using the info and policy_info dicts, determine the cause of failure."""
    if infos["target_detected"]:
        if was_false_positive(infos):
            return "false_positive"
        else:
            if infos["stop_called"]:
                return "bad_stop_true_positive"
            else:
                return "timeout_true_positive"
    else:
        if was_target_seen(infos):
            return "false_negative"
        else:
            if infos["traveled_stairs"]:
                cause = "never_saw_target_traveled_stairs"
            else:
                cause = "never_saw_target_did_not_travel_stairs"
            if not infos["top_down_map"]["is_feasible"]:
                return cause + "_likely_infeasible"
            else:
                return cause + "_feasible"


def was_target_seen(infos: Dict[str, Any]) -> bool:
    target_bboxes_mask = infos["top_down_map"]["target_bboxes_mask"]
    explored_area = infos["top_down_map"]["fog_of_war_mask"]
    target_bboxes_mask = cv2.dilate(target_bboxes_mask, np.ones((10, 10)))
    target_explored = bool(np.any(np.logical_and(explored_area, target_bboxes_mask)))
    return target_explored


def was_false_positive(infos: Dict[str, Any]) -> bool:
    """Return whether the point goal target is within a bounding box."""
    target_bboxes_mask = infos["top_down_map"]["target_bboxes_mask"]
    nav_goal_episodic_xy = infos["nav_goal"]
    nav_goal_episodic_xyz = np.array([nav_goal_episodic_xy[0], nav_goal_episodic_xy[1], 0]).reshape(1, 3)

    upper_bound = infos["top_down_map"]["upper_bound"]
    lower_bound = infos["top_down_map"]["lower_bound"]
    grid_resolution = infos["top_down_map"]["grid_resolution"]
    tf_episodic_to_global = infos["top_down_map"]["tf_episodic_to_global"]

    nav_goal_global_xyz = transform_points(tf_episodic_to_global, nav_goal_episodic_xyz)
    nav_goal_global_habitat = xyz_to_habitat(nav_goal_global_xyz)
    nav_goal_global_habitat_xy = nav_goal_global_habitat[:, [2, 0]]

    grid_xy = sim_xy_to_grid_xy(
        upper_bound,
        lower_bound,
        grid_resolution,
        nav_goal_global_habitat_xy,
        remove_duplicates=True,
    )

    try:
        return target_bboxes_mask[grid_xy[0, 0], grid_xy[0, 1]] == 0
    except IndexError:
        return True


def remove_numpy_arrays(d: Any) -> Any:
    """Drop non-JSON-serializable values (ndarray / tensor / bytes / huge lists)."""
    if isinstance(d, dict):
        out: Dict[str, Any] = {}
        for key, value in d.items():
            if key in _JSON_SKIP_KEYS:
                continue
            cleaned = remove_numpy_arrays(value)
            if cleaned is _DROP:
                continue
            out[key] = cleaned
        return out
    if isinstance(d, (list, tuple)):
        if len(d) > 0 and isinstance(d[0], (np.ndarray, bytes, bytearray)):
            return _DROP
        cleaned_list = []
        for item in d:
            cleaned = remove_numpy_arrays(item)
            if cleaned is _DROP:
                continue
            cleaned_list.append(cleaned)
        return cleaned_list
    if isinstance(d, np.ndarray):
        return _DROP
    if isinstance(d, (bytes, bytearray)):
        return _DROP
    # torch.Tensor without importing torch
    if hasattr(d, "detach") and hasattr(d, "cpu"):
        return _DROP
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    return d
