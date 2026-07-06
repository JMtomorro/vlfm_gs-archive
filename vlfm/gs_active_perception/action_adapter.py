"""Convert selected angular directions into legal Habitat discrete actions."""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional


@dataclass
class SelectedAction:
    name: str
    action_id: int
    reason: str


class ActionAdapter:
    def __init__(
        self,
        action_names: Iterable[str],
        turn_angle_deg: float = 30.0,
        look_angle_deg: float = 30.0,
        allow_turn_actions: bool = True,
        allow_look_actions: bool = True,
    ) -> None:
        self.action_names = list(action_names)
        self.action_to_id = {_normalize_name(name): idx for idx, name in enumerate(self.action_names)}
        self.turn_angle_deg = float(turn_angle_deg)
        self.look_angle_deg = float(look_angle_deg)
        self.yaw_threshold_deg = max(1.0, self.turn_angle_deg * 0.5)
        self.pitch_threshold_deg = max(1.0, self.look_angle_deg * 0.5)
        self.allow_turn_actions = bool(allow_turn_actions)
        self.allow_look_actions = bool(allow_look_actions)

    @classmethod
    def from_action_space(
        cls,
        action_space: object = None,
        action_names: Optional[Iterable[str]] = None,
        turn_angle_deg: float = 30.0,
        look_angle_deg: float = 30.0,
        allow_turn_actions: bool = True,
        allow_look_actions: bool = True,
    ) -> "ActionAdapter":
        names = list(action_names) if action_names is not None else _action_names_from_space(action_space)
        return cls(
            names,
            turn_angle_deg=turn_angle_deg,
            look_angle_deg=look_angle_deg,
            allow_turn_actions=allow_turn_actions,
            allow_look_actions=allow_look_actions,
        )

    def select_action(self, yaw_delta_deg: float, pitch_delta_deg: float) -> Optional[SelectedAction]:
        yaw = float(yaw_delta_deg)
        pitch = float(pitch_delta_deg)
        if self.allow_turn_actions and abs(yaw) > self.yaw_threshold_deg:
            if yaw > 0 and "turn_left" in self.action_to_id:
                return SelectedAction("TURN_LEFT", self.action_to_id["turn_left"], "yaw_delta_positive")
            if yaw < 0 and "turn_right" in self.action_to_id:
                return SelectedAction("TURN_RIGHT", self.action_to_id["turn_right"], "yaw_delta_negative")

        if self.allow_look_actions and abs(pitch) > self.pitch_threshold_deg:
            if pitch > 0 and {"look_up", "look_down"}.issubset(self.action_to_id):
                return SelectedAction("LOOK_UP", self.action_to_id["look_up"], "pitch_delta_positive")
            if pitch < 0 and {"look_up", "look_down"}.issubset(self.action_to_id):
                return SelectedAction("LOOK_DOWN", self.action_to_id["look_down"], "pitch_delta_negative")

        return None

    def opposite_look_action(self, action_name: str) -> Optional[SelectedAction]:
        normalized = _normalize_name(action_name)
        if normalized == "look_up" and "look_down" in self.action_to_id:
            return SelectedAction("LOOK_DOWN", self.action_to_id["look_down"], "restore_level_pitch")
        if normalized == "look_down" and "look_up" in self.action_to_id:
            return SelectedAction("LOOK_UP", self.action_to_id["look_up"], "restore_level_pitch")
        return None

    def is_stop(self, action_id: int) -> bool:
        return self.action_to_id.get("stop") == int(action_id)

    def is_look(self, action_name: str) -> bool:
        return _normalize_name(action_name) in {"look_up", "look_down"}


def _action_names_from_space(action_space: object = None) -> list[str]:
    if action_space is None:
        return ["stop", "move_forward", "turn_left", "turn_right", "look_up", "look_down"]
    spaces = getattr(action_space, "spaces", None)
    if isinstance(spaces, (dict, OrderedDict)):
        return list(spaces.keys())
    if isinstance(action_space, Mapping):
        return list(action_space.keys())
    return ["stop", "move_forward", "turn_left", "turn_right", "look_up", "look_down"]


def _normalize_name(name: str) -> str:
    return str(name).strip().lower()
