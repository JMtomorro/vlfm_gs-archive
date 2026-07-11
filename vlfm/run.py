# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import os

# The following imports require habitat to be installed, and despite not being used by
# this script itself, will register several classes and make them discoverable by Hydra.
# This run.py script is expected to only be used when habitat is installed, thus they
# are hidden here instead of in an __init__.py file. This avoids import errors when used
# in an environment without habitat, such as when doing real-world deployment. noqa is
# used to suppress the unused import and unsorted import warnings by ruff.
import vlfm.utils.frontier_numba_patch  # noqa: F401
import vlfm.utils.habitat_env_factory_patch  # noqa: F401
import vlfm.utils.vector_env_eval_patch  # noqa: F401
import vlfm.oracle.oracle_candidate_point_sensor  # noqa: F401
import vlfm.oracle.oracle_last_meter_sensor  # noqa: F401
import vlfm.oracle.oracle_stop_sensor  # noqa: F401
import vlfm.oracle.oracle_target_mask_sensor  # noqa: F401
import frontier_exploration  # noqa
import hydra  # noqa
from habitat import get_config  # noqa
from habitat.config import read_write
from habitat.config.default import patch_config
from habitat.config.default_structured_configs import register_hydra_plugin
from habitat_baselines.run import execute_exp
from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin
from omegaconf import DictConfig

import vlfm.measurements.traveled_stairs  # noqa: F401
import vlfm.obs_transformers.resize  # noqa: F401
import vlfm.policy.action_replay_policy  # noqa: F401
import vlfm.policy.habitat_policies  # noqa: F401
import vlfm.utils.vlfm_trainer  # noqa: F401


class HabitatConfigPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        search_path.append(provider="habitat", path="config/")


register_hydra_plugin(HabitatConfigPlugin)


def _should_keep_semantic_sensor(cfg: DictConfig) -> bool:
    oracle_cfg = cfg.get("oracle", None)
    if oracle_cfg and bool(oracle_cfg.get("keep_semantic_sensor", False)):
        return True
    lab_sensors = cfg.habitat.task.get("lab_sensors", {})
    return "oracle_target_mask" in lab_sensors


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="experiments/vlfm_objectnav_hm3d",
)
def main(cfg: DictConfig) -> None:
    assert os.path.isdir("data"), "Missing 'data/' directory!"
    if not os.path.isfile("data/dummy_policy.pth"):
        print("Dummy policy weights not found! Please run the following command first:")
        print("python -m vlfm.utils.generate_dummy_policy")
        exit(1)

    from omegaconf import OmegaConf
    import sys
    print(f"[VLFM-DEBUG] policy.name = {cfg.habitat_baselines.rl.policy.name}", file=sys.stderr, flush=True)
    gs_cfg = cfg.get("gs_active_perception", None)
    if gs_cfg:
        print(f"[VLFM-DEBUG] gs_active_perception.enabled = {gs_cfg.get('enabled', 'MISSING')}", file=sys.stderr, flush=True)
        print(f"[VLFM-DEBUG] gs_active_perception.backend = {gs_cfg.get('backend', 'MISSING')}", file=sys.stderr, flush=True)
    else:
        print("[VLFM-DEBUG] gs_active_perception NOT in config!", file=sys.stderr, flush=True)

    cfg = patch_config(cfg)
    with read_write(cfg):
        if not _should_keep_semantic_sensor(cfg):
            try:
                cfg.habitat.simulator.agents.main_agent.sim_sensors.pop("semantic_sensor")
            except KeyError:
                pass
    from vlfm.utils.habitat_env_factory_patch import rebind_construct_envs

    rebind_construct_envs()
    execute_exp(cfg, "eval" if cfg.habitat_baselines.evaluate else "train")


if __name__ == "__main__":
    main()
