# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

"""Patch Habitat VectorEnv workers for finite eval datasets.

Habitat's VectorEnv auto-resets envs after a done step. With cycle=False and a
finite dataset, the final successful reset can raise StopIteration before the
parent process receives the terminal transition. During evaluation this drops
the last episode result and surfaces as EOFError in the trainer.

This patch keeps the terminal transition, skips the failing auto-reset, and
annotates the info dict so evaluation can finish cleanly.
"""

from __future__ import annotations

import signal
from typing import Any, Callable, Optional, Tuple

from habitat.core.vector_env import (
    CALL_COMMAND,
    CLOSE_COMMAND,
    COUNT_EPISODES_COMMAND,
    EnvCountEpisodeWrapper,
    EnvObsDictWrapper,
    NUMBER_OF_EPISODE_NAME,
    OBSERVATION_SPACE_NAME,
    ORIG_ACTION_SPACE_NAME,
    RENDER_COMMAND,
    RESET_COMMAND,
    STEP_COMMAND,
    VectorEnv,
    ThreadedVectorEnv,
)
from habitat.core.vector_env import ACTION_SPACE_NAME  # separate for formatting


def _patched_worker_env(
    connection_read_fn: Callable,
    connection_write_fn: Callable,
    env_fn: Callable,
    env_fn_args: Tuple[Any],
    auto_reset_done: bool,
    mask_signals: bool = False,
    child_pipe: Optional[Any] = None,
    parent_pipe: Optional[Any] = None,
) -> None:
    if mask_signals:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        signal.signal(signal.SIGUSR2, signal.SIG_IGN)

    env = EnvCountEpisodeWrapper(EnvObsDictWrapper(env_fn(*env_fn_args)))
    if parent_pipe is not None:
        parent_pipe.close()

    try:
        command, data = connection_read_fn()
        while command != CLOSE_COMMAND:
            if command == STEP_COMMAND:
                observations, reward, done, info = env.step(data)

                if auto_reset_done and done:
                    try:
                        observations = env.reset()
                    except StopIteration:
                        # Preserve the terminal transition for the last episode
                        # in a finite, non-cycling evaluation dataset.
                        info = dict(info)
                        info["_vlfm_dataset_exhausted_after_done"] = True

                connection_write_fn((observations, reward, done, info))

            elif command == RESET_COMMAND:
                observations = env.reset()
                connection_write_fn(observations)

            elif command == RENDER_COMMAND:
                connection_write_fn(env.render(*data[0], **data[1]))

            elif command == CALL_COMMAND:
                function_name, function_args = data
                if function_args is None:
                    function_args = {}

                result_or_fn = getattr(env, function_name)

                if len(function_args) > 0 or callable(result_or_fn):
                    result = result_or_fn(**function_args)
                else:
                    result = result_or_fn

                connection_write_fn(result)

            elif command == COUNT_EPISODES_COMMAND:
                connection_write_fn(len(env.episodes))

            else:
                raise NotImplementedError(f"Unknown command {command}")

            command, data = connection_read_fn()
    except KeyboardInterrupt:
        pass
    finally:
        if child_pipe is not None:
            child_pipe.close()
        env.close()


def apply_vector_env_eval_patch() -> None:
    if getattr(VectorEnv, "_vlfm_eval_patch_applied", False):
        return

    VectorEnv._worker_env = staticmethod(_patched_worker_env)
    ThreadedVectorEnv._worker_env = staticmethod(_patched_worker_env)
    VectorEnv._vlfm_eval_patch_applied = True


apply_vector_env_eval_patch()
