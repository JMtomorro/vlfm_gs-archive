"""GS-based active camera perception for VLFM experiments."""

__all__ = [
    "ActionAdapter",
    "DirectionSelector",
    "GSActivePerceptionMixin",
    "GaussianMemory",
    "OpacityPanorama",
]


def __getattr__(name: str):
    if name == "ActionAdapter":
        from vlfm.gs_active_perception.action_adapter import ActionAdapter

        return ActionAdapter
    if name == "DirectionSelector":
        from vlfm.gs_active_perception.direction_selector import DirectionSelector

        return DirectionSelector
    if name == "GSActivePerceptionMixin":
        from vlfm.gs_active_perception.active_perception_policy_wrapper import GSActivePerceptionMixin

        return GSActivePerceptionMixin
    if name == "GaussianMemory":
        from vlfm.gs_active_perception.gaussian_memory import GaussianMemory

        return GaussianMemory
    if name == "OpacityPanorama":
        from vlfm.gs_active_perception.opacity_panorama import OpacityPanorama

        return OpacityPanorama
    raise AttributeError(name)
