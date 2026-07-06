import numpy as np

from vlfm.gs_active_perception.gaussian_memory import CameraIntrinsics
from vlfm.gs_active_perception.opacity_panorama import OpacityPanorama, OpacityPanoramaConfig
from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix


class FakeMemory:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def render(
        self,
        camera_pose: np.ndarray,
        intrinsics: CameraIntrinsics,
        width: int,
        height: int,
    ) -> dict[str, np.ndarray]:
        self.calls.append((width, height))
        yaw_signal = float(camera_pose[0, 0])
        opacity = np.full((height, width), 0.25 + 0.25 * yaw_signal, dtype=np.float32)
        return {"opacity": opacity}


def test_opacity_panorama_shapes_and_metadata() -> None:
    panorama = OpacityPanorama(
        OpacityPanoramaConfig(
            tau_opacity=0.3,
            yaw_min_deg=-30,
            yaw_max_deg=30,
            yaw_step_deg=30,
            pitch_min_deg=-15,
            pitch_max_deg=15,
            pitch_step_deg=15,
            render_width=4,
            render_height=5,
        )
    )
    memory = FakeMemory()
    pose = xyz_yaw_to_tf_matrix(np.asarray([0, 0, 1], dtype=np.float32), 0.0)

    result = panorama.render(
        memory,
        pose,
        CameraIntrinsics(fx=10.0, fy=10.0, min_depth=0.1, max_depth=5.0),
    )

    assert result.opacity_grid.shape == (3, 3)
    assert result.low_opacity_mask.shape == (3, 3)
    assert result.yaw_grid.shape == (3, 3)
    assert result.pitch_grid.shape == (3, 3)
    assert np.allclose(result.metadata["yaw_deg"][0], [-30, 0, 30])
    assert np.allclose(result.metadata["pitch_deg"][:, 0], [-15, 0, 15])
    assert memory.calls == [(4, 5)] * 9
