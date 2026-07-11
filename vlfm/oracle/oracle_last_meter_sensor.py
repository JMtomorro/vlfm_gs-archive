"""Read-only sensor for GT-triggered last-meter handoff."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

import numpy as np
from gym import spaces
from habitat import registry
from habitat.config.default_structured_configs import LabSensorConfig
from habitat.core.simulator import Sensor, SensorTypes, Simulator
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig


@registry.register_sensor
class OracleLastMeterSensor(Sensor):
    cls_uuid: str = "oracle_last_meter_probe"

    def __init__(self, sim: Simulator, config: DictConfig, *args: Any, **kwargs: Any) -> None:
        self._sim = sim
        self._semantic_sensor_uuid = str(getattr(config, "semantic_sensor_uuid", "semantic"))
        self._trigger_distance = float(getattr(config, "trigger_distance", 1.0))
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any) -> SensorTypes:
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args: Any, **kwargs: Any) -> spaces.Box:
        return spaces.Box(
            low=-np.finfo(np.float32).max,
            high=np.finfo(np.float32).max,
            shape=(6,),
            dtype=np.float32,
        )

    def get_observation(self, observations, episode, *args: Any, **kwargs: Any) -> np.ndarray:
        goal_object_ids: List[int] = []
        candidate_points: List[np.ndarray] = []
        for goal in getattr(episode, "goals", []) or []:
            object_id = getattr(goal, "object_id", None)
            if object_id is not None:
                try:
                    goal_object_ids.append(int(object_id))
                except (TypeError, ValueError):
                    pass
            for view_point in getattr(goal, "view_points", []) or []:
                candidate_points.append(np.asarray(view_point.agent_state.position, dtype=np.float32))

        if not candidate_points:
            return np.zeros((6,), dtype=np.float32)

        agent_position = self._sim.get_agent_state().position
        best_idx = None
        best_distance = None
        for idx, point in enumerate(candidate_points):
            distance = self._sim.geodesic_distance(agent_position, [point.tolist()], episode)
            if distance is None or not np.isfinite(distance):
                continue
            if best_distance is None or float(distance) < best_distance:
                best_distance = float(distance)
                best_idx = idx

        if best_idx is None or best_distance is None:
            return np.zeros((6,), dtype=np.float32)

        semantic_visible = False
        semantic_obs = observations.get(self._semantic_sensor_uuid) if isinstance(observations, dict) else None
        if semantic_obs is not None and goal_object_ids:
            semantic = np.asarray(semantic_obs)
            if semantic.ndim == 3 and semantic.shape[-1] == 1:
                semantic = semantic[..., 0]
            semantic_visible = bool(np.isin(semantic, np.asarray(goal_object_ids, dtype=semantic.dtype)).any())

        trigger = float(semantic_visible and best_distance <= self._trigger_distance)
        best_point = candidate_points[best_idx]
        return np.array(
            [trigger, float(best_distance), best_point[0], best_point[1], best_point[2], float(semantic_visible)],
            dtype=np.float32,
        )


@dataclass
class OracleLastMeterSensorConfig(LabSensorConfig):
    type: str = OracleLastMeterSensor.__name__
    semantic_sensor_uuid: str = "semantic"
    trigger_distance: float = 1.0


cs = ConfigStore.instance()
cs.store(
    package="habitat.task.lab_sensors.oracle_last_meter_sensor",
    group="habitat/task/lab_sensors",
    name="oracle_last_meter_sensor",
    node=OracleLastMeterSensorConfig,
)
