"""Read-only sensor that exposes a deterministic GT success-region point."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

import numpy as np
from gym import spaces
from habitat import registry
from habitat.config.default_structured_configs import LabSensorConfig
from habitat.core.simulator import Sensor, SensorTypes, Simulator
from habitat.tasks.nav.nav import quaternion_from_coeff
from habitat.utils.geometry_utils import quaternion_rotate_vector
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig


@registry.register_sensor
class OracleCandidatePointSensor(Sensor):
    cls_uuid: str = "oracle_candidate_point"

    def __init__(self, sim: Simulator, config: DictConfig, *args: Any, **kwargs: Any) -> None:
        self._sim = sim
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any) -> SensorTypes:
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args: Any, **kwargs: Any) -> spaces.Box:
        return spaces.Box(
            low=-np.finfo(np.float32).max,
            high=np.finfo(np.float32).max,
            shape=(4,),
            dtype=np.float32,
        )

    def get_observation(self, episode, *args: Any, **kwargs: Any) -> np.ndarray:
        candidates: List[np.ndarray] = [
            np.asarray(view_point.agent_state.position, dtype=np.float32)
            for goal in getattr(episode, "goals", []) or []
            for view_point in getattr(goal, "view_points", []) or []
        ]
        if not candidates:
            return np.zeros((4,), dtype=np.float32)

        reference_position = np.asarray(episode.start_position, dtype=np.float32)
        best_idx = None
        best_distance = None
        for idx, point in enumerate(candidates):
            distance = self._sim.geodesic_distance(reference_position, [point.tolist()], episode)
            if distance is None or not np.isfinite(distance):
                continue
            if best_distance is None or float(distance) < best_distance:
                best_distance = float(distance)
                best_idx = idx

        if best_idx is None:
            return np.zeros((4,), dtype=np.float32)

        best_point = candidates[best_idx]

        # Match Habitat's GPS sensor convention so policy goal[:2] lives in the same
        # episodic XY frame as observations["gps"].  Returning raw simulator xyz here
        # would incorrectly feed the vertical axis into PointNav.
        origin = np.asarray(episode.start_position, dtype=np.float32)
        rotation_world_start = quaternion_from_coeff(episode.start_rotation)
        point_in_episode = quaternion_rotate_vector(
            rotation_world_start.inverse(),
            best_point - origin,
        ).astype(np.float32)
        episodic_xy = np.array(
            [-point_in_episode[2], point_in_episode[0]],
            dtype=np.float32,
        )
        return np.array(
            [1.0, episodic_xy[0], episodic_xy[1], point_in_episode[1]],
            dtype=np.float32,
        )


@dataclass
class OracleCandidatePointSensorConfig(LabSensorConfig):
    type: str = OracleCandidatePointSensor.__name__


cs = ConfigStore.instance()
cs.store(
    package="habitat.task.lab_sensors.oracle_candidate_point_sensor",
    group="habitat/task/lab_sensors",
    name="oracle_candidate_point_sensor",
    node=OracleCandidatePointSensorConfig,
)
