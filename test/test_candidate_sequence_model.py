from __future__ import annotations

import numpy as np

from vlfm.candidate_admission.sequence_model import (
    SEQUENCE_FEATURE_NAMES,
    build_prefix_sequence_tensors,
    compute_sequence_normalization,
)


def _row(track_id: str, prefix_count: int, detector: float, point_count: float) -> dict:
    row = {
        "scene_id": "sceneA",
        "episode_id": "0",
        "track_id": track_id,
        "prefix_observation_count": prefix_count,
        "detector_mean": detector,
        "point_count_mean": point_count,
    }
    for name in SEQUENCE_FEATURE_NAMES:
        row[f"recent0_{name}"] = 0.0
    row["recent0_detector_confidence"] = detector
    row["recent0_point_count"] = point_count
    return row


def test_build_prefix_sequence_tensors_aligns_history_per_prefix() -> None:
    rows = [
        _row("track_b", 1, 0.8, 8.0),
        _row("track_a", 2, 0.7, 7.0),
        _row("track_a", 1, 0.6, 6.0),
    ]
    summary, sequence, lengths = build_prefix_sequence_tensors(rows, summary_feature_names=["detector_mean", "point_count_mean"])

    assert summary.shape == (3, 2)
    assert sequence.shape == (3, 2, len(SEQUENCE_FEATURE_NAMES))
    assert lengths.tolist() == [1, 2, 1]
    assert np.isclose(sequence[1, 0, 0], 0.6)
    assert np.isclose(sequence[1, 1, 0], 0.7)
    assert np.isclose(sequence[1, 0, 3], 6.0)
    assert np.isclose(sequence[1, 1, 3], 7.0)


def test_compute_sequence_normalization_ignores_padding() -> None:
    sequence = np.zeros((2, 3, 2), dtype=np.float32)
    sequence[0, 0, :] = [1.0, 10.0]
    sequence[0, 1, :] = [3.0, 30.0]
    sequence[1, 0, :] = [5.0, 50.0]
    lengths = np.asarray([2, 1], dtype=np.int64)

    mean, std = compute_sequence_normalization(sequence, lengths)

    assert np.allclose(mean, np.asarray([3.0, 30.0], dtype=np.float32))
    assert np.all(std > 0)
