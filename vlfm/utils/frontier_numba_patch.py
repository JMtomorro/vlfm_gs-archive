# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.
"""Patch frontier_exploration for numpy/numba dtype compatibility in VectorEnv workers."""

from __future__ import annotations

import numpy as np


def _contour_to_frontiers_py(contour: np.ndarray, unexplored_mask: np.ndarray) -> list:
    """Pure-Python copy of frontier_exploration.contour_to_frontiers (@njit)."""
    unexplored_mask = np.ascontiguousarray(np.asarray(unexplored_mask), dtype=np.uint8)
    contour = np.asarray(contour)
    bad_inds: list[int] = []
    num_contour_points = len(contour)
    for idx in range(num_contour_points):
        x, y = int(contour[idx][0][0]), int(contour[idx][0][1])
        if unexplored_mask[y, x] == 0:
            bad_inds.append(idx)
    frontiers = np.split(contour, bad_inds)
    filtered_frontiers: list[np.ndarray] = []
    front_last_split = (
        0 not in bad_inds
        and len(bad_inds) > 0
        and max(bad_inds) < num_contour_points - 2
    )
    for idx, f in enumerate(frontiers):
        if len(f) > 2 or (idx == 0 and front_last_split):
            if idx == 0:
                filtered_frontiers.append(f)
            else:
                filtered_frontiers.append(f[1:])
    if len(filtered_frontiers) > 1 and front_last_split:
        last_frontier = filtered_frontiers.pop()
        filtered_frontiers[0] = np.concatenate((last_frontier, filtered_frontiers[0]))
    return filtered_frontiers


def _get_frontier_midpoint_py(frontier: np.ndarray) -> np.ndarray:
    """Pure-Python copy of frontier_exploration.get_frontier_midpoint (@njit)."""
    frontier = np.asarray(frontier)
    line_segments = np.concatenate((frontier[:-1], frontier[1:]), axis=1).reshape(
        (-1, 2, 2)
    )
    line_lengths = np.sqrt(
        np.square(line_segments[:, 0, 0] - line_segments[:, 1, 0])
        + np.square(line_segments[:, 0, 1] - line_segments[:, 1, 1])
    )
    cum_sum = np.cumsum(line_lengths)
    total_length = cum_sum[-1]
    half_length = total_length / 2
    line_segment_idx = int(np.argmax(cum_sum > half_length))
    line_segment = line_segments[line_segment_idx]
    line_length = line_lengths[line_segment_idx]
    length_up_to = cum_sum[line_segment_idx - 1] if line_segment_idx > 0 else 0
    proportion = (half_length - length_up_to) / line_length
    midpoint = line_segment[0] + proportion * (line_segment[1] - line_segment[0])
    return midpoint


def apply_frontier_numba_patch() -> None:
    import frontier_exploration.frontier_detection as fd

    if getattr(fd, "_vlfm_numba_patch_applied", False):
        return

    import cv2

    fd.contour_to_frontiers = _contour_to_frontiers_py
    fd.get_frontier_midpoint = _get_frontier_midpoint_py

    def detect_frontiers(
        full_map: np.ndarray,
        explored_mask: np.ndarray,
        area_thresh: int = -1,
    ):
        full_map = np.ascontiguousarray(np.asarray(full_map), dtype=np.uint8)
        explored_mask = np.ascontiguousarray(np.asarray(explored_mask), dtype=np.uint8)

        filtered_explored_mask = fd.filter_out_small_unexplored(
            full_map, explored_mask, area_thresh
        )
        contours, _ = cv2.findContours(
            filtered_explored_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        unexplored_mask = np.where(filtered_explored_mask > 0, 0, full_map)
        unexplored_mask = cv2.blur(
            np.where(unexplored_mask > 0, 255, unexplored_mask).astype(np.uint8),
            (3, 3),
        )
        unexplored_mask = np.ascontiguousarray(unexplored_mask, dtype=np.uint8)

        frontiers = []
        for contour in contours:
            contour_pts = fd.interpolate_contour(contour)
            frontiers.extend(fd.contour_to_frontiers(contour_pts, unexplored_mask))
        return frontiers

    fd.detect_frontiers = detect_frontiers
    fd._vlfm_numba_patch_applied = True


apply_frontier_numba_patch()
