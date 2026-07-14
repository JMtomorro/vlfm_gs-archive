from __future__ import annotations

from vlfm.candidate_admission.config import CandidateAdmissionConfig


def test_default_config_is_disabled():
    cfg = CandidateAdmissionConfig.from_config(None)
    assert cfg.enabled is False
    assert cfg.mode == "passthrough"


def test_nested_config_loads():
    cfg = CandidateAdmissionConfig.from_config(
        {
            "enabled": True,
            "mode": "oracle_track",
            "tracking": {"match_distance_m": 0.5},
            "verifier": {"oracle_min_observations": 3},
            "logging": {"output_dir": "tmp/out"},
        }
    )
    assert cfg.enabled is True
    assert cfg.mode == "oracle_track"
    assert cfg.tracking.match_distance_m == 0.5
    assert cfg.verifier.oracle_min_observations == 3
    assert cfg.logging.output_dir == "tmp/out"


def test_unknown_mode_raises():
    try:
        CandidateAdmissionConfig.from_config({"mode": "bad_mode"})
    except ValueError as exc:
        assert "Unknown candidate admission mode" in str(exc)
    else:
        raise AssertionError("expected ValueError")
