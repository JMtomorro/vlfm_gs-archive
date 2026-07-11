"""Read-only goal-instance mask sensor backed by Habitat semantic observations."""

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
class OracleTargetMaskSensor(Sensor):
    cls_uuid: str = "oracle_target_mask"

    def __init__(self, sim: Simulator, config: DictConfig, *args: Any, **kwargs: Any) -> None:
        self._sim = sim
        self._semantic_sensor_uuid = str(getattr(config, "semantic_sensor_uuid", "semantic"))
        self._height = int(getattr(config, "height", 480))
        self._width = int(getattr(config, "width", 640))
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any) -> SensorTypes:
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args: Any, **kwargs: Any) -> spaces.Box:
        return spaces.Box(low=0, high=1, shape=(self._height, self._width, 1), dtype=np.uint8)

    def get_observation(self, observations, episode, *args: Any, **kwargs: Any) -> np.ndarray:
        semantic_obs = None
        if isinstance(observations, dict):
            semantic_obs = observations.get(self._semantic_sensor_uuid)
        if semantic_obs is None:
            return np.zeros((self._height, self._width, 1), dtype=np.uint8)

        semantic = np.asarray(semantic_obs)
        if semantic.ndim == 3 and semantic.shape[-1] == 1:
            semantic = semantic[..., 0]
        goal_object_ids: List[int] = []
        for goal in getattr(episode, "goals", []) or []:
            object_id = getattr(goal, "object_id", None)
            if object_id is None:
                continue
            try:
                goal_object_ids.append(int(object_id))
            except (TypeError, ValueError):
                continue
        if not goal_object_ids:
            return np.zeros((*semantic.shape[:2], 1), dtype=np.uint8)

        target_mask = np.isin(semantic, np.asarray(goal_object_ids, dtype=semantic.dtype))
        return target_mask.astype(np.uint8)[..., None]


@dataclass
class OracleTargetMaskSensorConfig(LabSensorConfig):
    type: str = OracleTargetMaskSensor.__name__
    semantic_sensor_uuid: str = "semantic"
    height: int = 480
    width: int = 640


cs = ConfigStore.instance()
cs.store(
    package="habitat.task.lab_sensors.oracle_target_mask_sensor",
    group="habitat/task/lab_sensors",
    name="oracle_target_mask_sensor",
    node=OracleTargetMaskSensorConfig,
)
