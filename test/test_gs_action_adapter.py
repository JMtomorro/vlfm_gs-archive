from collections import OrderedDict
from types import SimpleNamespace

from vlfm.gs_active_perception.action_adapter import ActionAdapter


ACTION_NAMES = ["stop", "move_forward", "turn_left", "turn_right", "look_up", "look_down"]


def test_turn_and_look_mapping_uses_config_order() -> None:
    adapter = ActionAdapter(ACTION_NAMES, turn_angle_deg=30, look_angle_deg=30)

    assert adapter.select_action(20, 0).name == "TURN_LEFT"
    assert adapter.select_action(20, 0).action_id == 2
    assert adapter.select_action(-20, 0).name == "TURN_RIGHT"
    assert adapter.select_action(-20, 0).action_id == 3
    assert adapter.select_action(0, 20).name == "LOOK_UP"
    assert adapter.select_action(0, 20).action_id == 4
    assert adapter.select_action(0, -20).name == "LOOK_DOWN"
    assert adapter.select_action(0, -20).action_id == 5


def test_thresholds_require_half_action_angle() -> None:
    adapter = ActionAdapter(ACTION_NAMES, turn_angle_deg=30, look_angle_deg=20)

    assert adapter.select_action(15, 0) is None
    assert adapter.select_action(15.1, 0).name == "TURN_LEFT"
    assert adapter.select_action(0, 10) is None
    assert adapter.select_action(0, 10.1).name == "LOOK_UP"


def test_can_disable_turn_or_look_actions() -> None:
    no_turn = ActionAdapter(ACTION_NAMES, allow_turn_actions=False)
    no_look = ActionAdapter(ACTION_NAMES, allow_look_actions=False)

    assert no_turn.select_action(40, 0) is None
    assert no_look.select_action(0, 40) is None


def test_missing_look_actions_degrades_to_none() -> None:
    adapter = ActionAdapter(["stop", "move_forward", "turn_left", "turn_right"], look_angle_deg=30)

    assert adapter.select_action(0, 30) is None
    assert adapter.opposite_look_action("LOOK_UP") is None


def test_one_sided_look_action_degrades_to_none() -> None:
    adapter = ActionAdapter(["stop", "move_forward", "turn_left", "turn_right", "look_up"], look_angle_deg=30)

    assert adapter.select_action(0, 30) is None
    assert adapter.opposite_look_action("LOOK_UP") is None


def test_reads_action_space_spaces_keys_when_names_omitted() -> None:
    action_space = SimpleNamespace(spaces=OrderedDict((name, object()) for name in ACTION_NAMES))

    adapter = ActionAdapter.from_action_space(action_space, turn_angle_deg=30, look_angle_deg=30)

    assert adapter.select_action(-20, 0).action_id == 3
    assert adapter.opposite_look_action("LOOK_UP").action_id == 5
