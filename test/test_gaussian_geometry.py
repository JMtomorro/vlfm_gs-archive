import numpy as np

from vlfm.gs_active_perception.gaussian_geometry import (
    LOCAL_THIN_AXIS,
    estimate_world_normals_from_depth,
    quats_from_normals,
)
from vlfm.gs_active_perception.gaussian_memory import _SH_C0, _SH_C1, _build_sh_coeffs


def _rotate_vector(quat_wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    vec = np.asarray(vector, dtype=np.float32)
    quat_vec = np.array([x, y, z], dtype=np.float32)
    t = 2.0 * np.cross(quat_vec, vec)
    return vec + w * t + np.cross(quat_vec, t)


def test_quats_from_normals_align_local_z() -> None:
    normals = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    quats = quats_from_normals(normals)
    for quat, normal in zip(quats, normals):
        rotated = _rotate_vector(quat, LOCAL_THIN_AXIS)
        assert np.allclose(rotated, normal, atol=1e-4)


def test_estimate_normals_on_planar_depth() -> None:
    width, height = 64, 48
    depth = np.full((height, width), 2.0, dtype=np.float32)
    fx = fy = 64.0
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    px = np.array([32.0], dtype=np.float32)
    py = np.array([24.0], dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)

    normals = estimate_world_normals_from_depth(depth, px, py, pose, fx, fy, cx, cy, neighbor_delta=2)
    assert normals.shape == (1, 3)
    assert np.allclose(np.linalg.norm(normals[0]), 1.0, atol=1e-4)
    assert abs(normals[0, 0]) > 0.9


def test_sh0_coefficients_reconstruct_rgb_with_3dgs_offset() -> None:
    rgb = np.array([[0.2, 0.5, 0.8], [0.9, 0.1, 0.4]], dtype=np.float32)
    normals = np.full((2, 3), np.nan, dtype=np.float32)

    coeffs = _build_sh_coeffs(rgb, normals, sh_degree=1, viewdep_strength=0.0)
    reconstructed = float(_SH_C0) * coeffs[:, 0, :] + 0.5

    assert coeffs.shape == (2, 4, 3)
    assert np.allclose(reconstructed, rgb, atol=1e-6)


def test_sh1_coefficients_follow_3dgs_first_order_signs() -> None:
    rgb = np.array([[0.4, 0.6, 0.8]], dtype=np.float32)
    normal = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    view_dir = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    strength = 0.1

    coeffs = _build_sh_coeffs(rgb, normal, sh_degree=1, viewdep_strength=strength)
    first_order = (
        -float(_SH_C1) * view_dir[1] * coeffs[:, 1, :]
        + float(_SH_C1) * view_dir[2] * coeffs[:, 2, :]
        - float(_SH_C1) * view_dir[0] * coeffs[:, 3, :]
    )
    expected = np.minimum(rgb, 1.0 - rgb) * strength

    assert np.allclose(first_order, expected, atol=1e-6)
