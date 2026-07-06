# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

"""Hydra CLI overrides set habitat.dataset.content_scenes to a read-only ListConfig.
habitat_baselines.common.construct_vector_env shuffles that list in-place.

We wrap construct_envs and temporarily patch random.shuffle so readonly lists are
shuffled on a plain copy and written back into config. Also re-bind ppo_trainer's
imported construct_envs reference (import-time binding bypasses module-level patch).
"""

from __future__ import annotations

import random
from typing import Any, Callable

from habitat.config import read_write
from omegaconf import OmegaConf


def _wrap_construct_envs(
    orig: Callable[..., Any],
    config: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    orig_shuffle = random.shuffle

    def shuffle_readonly_safe(scenes: Any) -> None:
        try:
            orig_shuffle(scenes)
        except Exception as exc:
            if "Readonly" not in type(exc).__name__:
                raise
            scenes_list = list(OmegaConf.to_container(scenes, resolve=True))
            orig_shuffle(scenes_list)
            with read_write(config):
                config.habitat.dataset.content_scenes = scenes_list

    random.shuffle = shuffle_readonly_safe
    try:
        return orig(config, *args, **kwargs)
    finally:
        random.shuffle = orig_shuffle


def _make_patched(orig: Callable[..., Any]) -> Callable[..., Any]:
    def patched(config, *args, **kwargs):
        return _wrap_construct_envs(orig, config, *args, **kwargs)

    return patched


def _patch_construct_vector_env() -> None:
    import habitat_baselines.common.construct_vector_env as cve

    patched = _make_patched(cve.construct_envs)
    cve.construct_envs = patched

    try:
        import habitat_baselines.rl.ppo.ppo_trainer as ppo_trainer

        ppo_trainer.construct_envs = patched
    except ImportError:
        pass


def _patch_habitat_env_factory() -> bool:
    try:
        from habitat_baselines.common.habitat_env_factory import HabitatVectorEnvFactory

        orig = HabitatVectorEnvFactory.construct_envs

        def patched(self, config, *args, **kwargs):
            return _wrap_construct_envs(
                lambda c, *a, **k: orig(self, c, *a, **k),
                config,
                *args,
                **kwargs,
            )

        HabitatVectorEnvFactory.construct_envs = patched
        return True
    except ImportError:
        return False


if not _patch_habitat_env_factory():
    _patch_construct_vector_env()


def rebind_construct_envs() -> None:
    """Re-bind ppo_trainer's import-time construct_envs reference after patches."""
    try:
        import habitat_baselines.common.construct_vector_env as cve
        import habitat_baselines.rl.ppo.ppo_trainer as ppo_trainer

        ppo_trainer.construct_envs = cve.construct_envs
    except ImportError:
        pass


rebind_construct_envs()
