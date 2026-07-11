"""Read-only sensor for official-equivalent STOP success probing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from gym import spaces
from habitat import registry
from habitat.config.default_structured_configs import LabSensorConfig
from habitat.core.simulator import Sensor, SensorTypes, Simulator
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig


@registry.register_sensor
class OracleStopProbeSensor(Sensor):
    cls_uuid: str = "oracle_stop_probe"

    def __init__(self, sim: Simulator, config: DictConfig, task: Any, *args: Any, **kwargs: Any) -> None:
        self._sim = sim
        self._task = task
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any) -> SensorTypes:
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args: Any, **kwargs: Any) -> spaces.Box:
        return spaces.Box(
            low=-np.finfo(np.float32).max,
            high=np.finfo(np.float32).max,
            shape=(2,),
            dtype=np.float32,
        )

    def get_observation(self, episode, *args: Any, **kwargs: Any) -> np.ndarray:
        current_position = self._sim.get_agent_state().position
        episode_view_points = [
            view_point.agent_state.position
            for goal in episode.goals
            for view_point in goal.view_points
        ]
        distance_to_target = self._sim.geodesic_distance(current_position, episode_view_points, episode)
        success_distance = 0.1
        try:
            success_cfg = self._task._config.measurements["success"]
            success_distance = float(success_cfg.success_distance)
        except Exception:
            pass
        success_if_stop_now = float(distance_to_target < success_distance)
        return np.array([success_if_stop_now, float(distance_to_target)], dtype=np.float32)


@dataclass
class OracleStopProbeSensorConfig(LabSensorConfig):
    type: str = OracleStopProbeSensor.__name__


cs = ConfigStore.instance()
cs.store(
    package="habitat.task.lab_sensors.oracle_stop_probe_sensor",
    group="habitat/task/lab_sensors",
    name="oracle_stop_probe_sensor",
    node=OracleStopProbeSensorConfig,
)
