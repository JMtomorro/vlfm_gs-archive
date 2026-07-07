import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


class TensorStub:
    def __init__(self, value: object) -> None:
        self.value = np.asarray(value)

    def __getitem__(self, key: object) -> "TensorStub":
        return TensorStub(self.value[key])

    def item(self) -> object:
        return self.value.item()

    def reshape(self, *shape: int) -> "TensorStub":
        return TensorStub(self.value.reshape(*shape))

    def clone(self) -> "TensorStub":
        return TensorStub(self.value.copy())

    def detach(self) -> "TensorStub":
        return self

    def cpu(self) -> "TensorStub":
        return self

    def numpy(self) -> np.ndarray:
        return self.value


def _install_dependency_stubs() -> None:
    torch_module = types.ModuleType("torch")
    torch_module.Tensor = TensorStub
    torch_module.long = "long"
    torch_module.tensor = lambda value, dtype=None: TensorStub(value)
    torch_module.full_like = lambda like, fill_value: TensorStub(np.full_like(like.value, fill_value))
    sys.modules.setdefault("torch", torch_module)

    depth_module = types.ModuleType("depth_camera_filtering")
    depth_module.filter_depth = lambda depth, blur_type=None: depth
    sys.modules.setdefault("depth_camera_filtering", depth_module)

    yaml_module = types.ModuleType("yaml")
    yaml_module.safe_dump = lambda data, stream, sort_keys=False: stream.write("{}\n")
    sys.modules.setdefault("yaml", yaml_module)

    cv2_module = types.ModuleType("cv2")
    cv2_module.NORM_MINMAX = 0
    cv2_module.CV_8U = 0
    cv2_module.COLORMAP_VIRIDIS = 0
    cv2_module.BORDER_CONSTANT = 0
    cv2_module.INTER_NEAREST = 0
    cv2_module.normalize = lambda src, dst, alpha, beta, norm_type, dtype: src.astype(np.uint8)
    cv2_module.applyColorMap = lambda image, color_map: np.repeat(image[..., None], 3, axis=2)
    cv2_module.copyMakeBorder = lambda image, top, bottom, left, right, borderType, value: image
    cv2_module.circle = lambda image, center, radius, color, thickness: image
    cv2_module.resize = lambda image, dsize, interpolation=0: np.repeat(
        np.repeat(image, max(1, dsize[1] // max(1, image.shape[0])), axis=0),
        max(1, dsize[0] // max(1, image.shape[1])),
        axis=1,
    )[: dsize[1], : dsize[0]]
    cv2_module.imwrite = lambda path, image: True
    sys.modules.setdefault("cv2", cv2_module)

    omegaconf_module = types.ModuleType("omegaconf")

    class DictConfig(dict):
        pass

    class OmegaConf:
        @staticmethod
        def to_container(config: object, resolve: bool = True) -> object:
            return dict(config)

    omegaconf_module.DictConfig = DictConfig
    omegaconf_module.OmegaConf = OmegaConf
    sys.modules.setdefault("omegaconf", omegaconf_module)

    policy_module = types.ModuleType("habitat_baselines.rl.ppo.policy")

    @dataclass
    class PolicyActionData:
        actions: TensorStub
        rnn_hidden_states: object
        policy_info: list[dict[str, object]]

    policy_module.PolicyActionData = PolicyActionData
    for module_name in [
        "habitat_baselines",
        "habitat_baselines.rl",
        "habitat_baselines.rl.ppo",
    ]:
        sys.modules.setdefault(module_name, types.ModuleType(module_name))
    sys.modules.setdefault("habitat_baselines.rl.ppo.policy", policy_module)


_install_dependency_stubs()

from habitat_baselines.rl.ppo.policy import PolicyActionData

from vlfm.gs_active_perception.action_adapter import SelectedAction
from vlfm.gs_active_perception.active_perception_policy_wrapper import GSActivePerceptionMixin


class DummyParent:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.parent_act_calls = 0
        self.memory_updates = 0
        self._camera_height = 1.0
        self._fx = 10.0
        self._fy = 10.0
        self._min_depth = 0.1
        self._max_depth = 5.0

    def _reset(self) -> None:
        self.reset_called = True

    def act(
        self,
        observations: object,
        rnn_hidden_states: object,
        prev_actions: TensorStub,
        masks: TensorStub,
        deterministic: bool = False,
    ) -> PolicyActionData:
        self.parent_act_calls += 1
        return PolicyActionData(actions=TensorStub([[1]]), rnn_hidden_states=rnn_hidden_states, policy_info=[{}])


class DummyPolicy(GSActivePerceptionMixin, DummyParent):
    def _extract_gs_frame(self, observations: object) -> dict[str, object]:
        return {"pose": np.eye(4, dtype=np.float32), "yaw": 0.0}

    def _update_gs_memory(self, frame: dict[str, object]) -> None:
        self.memory_updates += 1


def test_restore_look_step_updates_gs_and_skips_parent_policy() -> None:
    policy = DummyPolicy(
        gs_active_config={"enabled": True, "debug": False},
        gs_active_action_names=["stop", "move_forward", "turn_left", "turn_right", "look_up", "look_down"],
    )
    policy._gs_restore_action = SelectedAction("LOOK_DOWN", 5, "restore_level_pitch")

    action_data = policy.act({}, None, TensorStub([[4]]), TensorStub([1]), deterministic=False)

    assert policy.memory_updates == 1
    assert policy.parent_act_calls == 0
    assert policy._gs_restore_action is None
    assert action_data.actions.item() == 5
    assert action_data.policy_info[0]["gs_active_reason"] == "restore_level_pitch"


def test_policy_info_contains_gs_panorama_and_debug_text() -> None:
    policy = DummyPolicy(
        gs_active_config={"enabled": True, "debug": False},
        gs_active_action_names=["stop", "move_forward", "turn_left", "turn_right", "look_up", "look_down"],
    )
    policy._gs_last_status = "no_valid_low_opacity_cluster"
    policy._gs_last_selection = SimpleNamespace(target_yaw_delta_deg=15.0, target_pitch_delta_deg=0.0, cluster_size=6)
    policy._gs_last_panorama = SimpleNamespace(
        opacity_grid=np.asarray([[0.2, 0.6], [0.4, 0.8]], dtype=np.float32),
        low_opacity_mask=np.asarray([[True, False], [True, False]]),
        yaw_grid=np.asarray([[-15.0, 15.0], [-15.0, 15.0]], dtype=np.float32),
        pitch_grid=np.asarray([[-10.0, -10.0], [10.0, 10.0]], dtype=np.float32),
    )
    policy._gs_last_render = {
        "opacity": np.asarray(
            [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5], [0.3, 0.4, 0.5, 0.6], [0.4, 0.5, 0.6, 0.7]],
            dtype=np.float32,
        ),
    }
    policy._gs_last_previews = [
        {"rgb": np.full((4, 4, 3), 0.2, dtype=np.float32)},
        {"rgb": np.full((4, 4, 3), 0.5, dtype=np.float32)},
        {"rgb": np.full((4, 4, 3), 0.8, dtype=np.float32)},
    ]

    info = policy._active_policy_info(None, {"yaw": 0.0})

    assert "gs_panorama" in info
    assert "gs_active_debug" in info
    assert "gs_active_debug" in info["render_below_images"]
    assert info["gs_active_reason"] == "no_valid_low_opacity_cluster"
    assert info["gs_panorama"].ndim == 3


def test_global_low_opacity_panorama_skips_action_insertion() -> None:
    policy = DummyPolicy(
        gs_active_config={"enabled": True, "debug": False, "max_low_opacity_ratio_for_action": 0.7},
        gs_active_action_names=["stop", "move_forward", "turn_left", "turn_right", "look_up", "look_down"],
    )
    policy._gs_decision_count = 10
    policy._gs_memory = SimpleNamespace(
        num_gaussians=lambda: 1,
        render=lambda pose, intrinsics, width, height: {
            "rgb": np.zeros((height, width, 3), dtype=np.float32),
            "opacity": np.zeros((height, width), dtype=np.float32),
        },
    )
    policy._gs_panorama = SimpleNamespace(
        render=lambda memory, pose, intrinsics: SimpleNamespace(
            opacity_grid=np.zeros((3, 3), dtype=np.float32),
            low_opacity_mask=np.ones((3, 3), dtype=bool),
            yaw_grid=np.zeros((3, 3), dtype=np.float32),
            pitch_grid=np.zeros((3, 3), dtype=np.float32),
        )
    )
    policy._gs_selector = SimpleNamespace(select=lambda *args, **kwargs: None)

    action = policy._maybe_select_active_action(
        PolicyActionData(actions=TensorStub([[1]]), rnn_hidden_states=None, policy_info=[{}]),
        {"pose": np.eye(4, dtype=np.float32), "intrinsics": None, "yaw": 0.0},
        was_initializing=False,
    )

    assert action is None
    assert policy._gs_last_status == "skip_global_low_opacity"
