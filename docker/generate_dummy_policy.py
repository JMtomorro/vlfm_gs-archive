#!/usr/bin/env python3
"""Create dummy_policy.pth; registers VLFM Hydra configs like vlfm.run does."""
import torch
from habitat import get_config
from habitat.config.default_structured_configs import register_hydra_plugin
from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin

import frontier_exploration  # noqa: F401
import vlfm.measurements.traveled_stairs  # noqa: F401
import vlfm.policy.habitat_policies  # noqa: F401


class HabitatConfigPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        search_path.append(provider="habitat", path="config/")


register_hydra_plugin(HabitatConfigPlugin)


def save_dummy_policy(filename: str) -> None:
    config = get_config("config/experiments/vlfm_objectnav_hm3d.yaml")
    torch.save(
        {
            "config": config,
            "extra_state": {"step": 0},
            "state_dict": {},
        },
        filename,
    )


if __name__ == "__main__":
    save_dummy_policy("data/dummy_policy.pth")
    print("Dummy policy weights saved to data/dummy_policy.pth")
