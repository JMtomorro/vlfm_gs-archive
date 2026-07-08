"""Geometry helpers for oriented Gaussian splats."""

from __future__ import annotations

import numpy as np

LOCAL_THIN_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def estimate_world_normals_from_depth(
    depth_m: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pose: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    neighbor_delta: int = 1,
) -> np.ndarray:
    """Estimate outward-facing surface normals in world coordinates."""
    depth = np.asarray(depth_m, dtype=np.float32)
    px_f = np.asarray(px, dtype=np.float32).reshape(-1)
    py_f = np.asarray(py, dtype=np.float32).reshape(-1)
    height, width = depth.shape
    delta = max(1, int(neighbor_delta))

    px_i = np.clip(np.rint(px_f).astype(np.int32), 0, width - 1)
    py_i = np.clip(np.rint(py_f).astype(np.int32), 0, height - 1)

    def _depth_at(x_idx: np.ndarray, y_idx: np.ndarray) -> np.ndarray:
        x_idx = np.clip(x_idx, 0, width - 1)
        y_idx = np.clip(y_idx, 0, height - 1)
        return depth[y_idx, x_idx]

    z_c = _depth_at(px_i, py_i)
    z_rx = _depth_at(px_i + delta, py_i)
    z_lx = _depth_at(px_i - delta, py_i)
    z_uy = _depth_at(px_i, py_i - delta)
    z_dy = _depth_at(px_i, py_i + delta)

    p_c = _backproject_camera(z_c, px_f, py_f, fx, fy, cx, cy)
    p_rx = _backproject_camera(z_rx, px_f + float(delta), py_f, fx, fy, cx, cy)
    p_lx = _backproject_camera(z_lx, px_f - float(delta), py_f, fx, fy, cx, cy)
    p_uy = _backproject_camera(z_uy, px_f, py_f - float(delta), fx, fy, cx, cy)
    p_dy = _backproject_camera(z_dy, px_f, py_f + float(delta), fx, fy, cx, cy)

    tangent_u = p_rx - p_lx
    tangent_v = p_dy - p_uy
    normals_cam = np.cross(tangent_u, tangent_v)
    normals_cam = _normalize_rows(normals_cam)

    valid = (
        np.isfinite(z_c)
        & np.isfinite(z_rx)
        & np.isfinite(z_lx)
        & np.isfinite(z_uy)
        & np.isfinite(z_dy)
        & np.isfinite(normals_cam).all(axis=1)
        & (np.linalg.norm(normals_cam, axis=1) > 1e-6)
    )

    # Visible surfaces should face the camera at the origin in camera coordinates.
    face_camera = np.sum(normals_cam * p_c, axis=1) > 0.0
    normals_cam[face_camera] *= -1.0

    rotation = np.asarray(pose, dtype=np.float32)[:3, :3]
    normals_world = normals_cam @ rotation.T
    normals_world = _normalize_rows(normals_world)
    normals_world[~valid] = np.nan
    return normals_world.astype(np.float32)


def quats_from_normals(normals_world: np.ndarray) -> np.ndarray:
    """Map world normals to wxyz quaternions that align local +Z with each normal."""
    normals = np.asarray(normals_world, dtype=np.float32).reshape(-1, 3)
    quats = np.zeros((normals.shape[0], 4), dtype=np.float32)
    quats[:, 0] = 1.0

    valid = np.isfinite(normals).all(axis=1) & (np.linalg.norm(normals, axis=1) > 1e-6)
    if not np.any(valid):
        return quats

    from_axis = np.broadcast_to(LOCAL_THIN_AXIS, normals[valid].shape)
    quats[valid] = _quat_rotate_vectors(from_axis, normals[valid])
    return quats


def _backproject_camera(
    depth: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    z = np.asarray(depth, dtype=np.float32).reshape(-1)
    px_np = np.asarray(px, dtype=np.float32).reshape(-1)
    py_np = np.asarray(py, dtype=np.float32).reshape(-1)
    x_forward = z
    y_left = -(px_np - float(cx)) * z / float(fx)
    z_up = -(py_np - float(cy)) * z / float(fy)
    return np.stack([x_forward, y_left, z_up], axis=1)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    out = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    safe = norms > 1e-8
    out = np.where(safe, out / np.maximum(norms, 1e-8), 0.0)
    return out


def _quat_rotate_vectors(from_vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
    src = _normalize_rows(np.asarray(from_vec, dtype=np.float32))
    dst = _normalize_rows(np.asarray(to_vec, dtype=np.float32))
    quats = np.zeros((src.shape[0], 4), dtype=np.float32)
    quats[:, 0] = 1.0

    dot = np.sum(src * dst, axis=1)
    cross = np.cross(src, dst)
    norm_cross = np.linalg.norm(cross, axis=1)

    near_parallel = dot > 0.999999
    near_opposite = dot < -0.999999
    general = ~(near_parallel | near_opposite)

    quats[near_parallel] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    if np.any(near_opposite):
        for idx in np.where(near_opposite)[0]:
            axis = _orthogonal_unit(src[idx])
            quats[idx] = np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float32)

    if np.any(general):
        w = 1.0 + dot[general]
        q = np.concatenate(
            [
                w.reshape(-1, 1),
                cross[general],
            ],
            axis=1,
        )
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        quats[general] = q.astype(np.float32)

    return quats


def _orthogonal_unit(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float32).reshape(3)
    if abs(vec[0]) < 0.9:
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    axis = np.cross(vec, helper)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return axis / norm
