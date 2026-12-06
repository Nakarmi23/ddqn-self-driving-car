"""Reward designs (GLOSSARY.md) behind one interface (issue #28).

`Game` builds a `StepSnapshot` after each step's physics, checkpoint and
collision checks and hands it to the active design, which returns the
scalar reward and its named reward components. The design owns every term,
its terminal penalty included; `Game` computes none of them.

A design is chosen with the REWARD_DESIGN env var (default D1) and one of
its named configs with REWARD_CONFIG (default "default"). One module per
design; register it in `_designs()`.
"""
import dataclasses
from typing import List, Mapping, Optional, Tuple

DEFAULT_DESIGN = "D1"
DEFAULT_CONFIG = "default"


@dataclasses.dataclass(frozen=True)
class CarPose:
    """The car's kinematic state at one instant."""
    x: float
    y: float
    front_x: float
    front_y: float
    angle: float  # radians; heading in screen space is angle + pi/2
    vel: float  # signed, px/step

    @classmethod
    def of(cls, car):
        return cls(car.x, car.y, car.front.x, car.front.y, car.angle, car.vel)


@dataclasses.dataclass(frozen=True)
class StepSnapshot:
    """What a reward design may read about one environment step, taken
    after the car moved and the checkpoint and collision checks ran."""
    before: CarPose  # at the start of the step
    after: CarPose  # at the end of the step
    max_vel: float
    # (hit distance, ray length) per ray, after the step.
    ray_hits: Tuple[Tuple[float, float], ...]
    checkpoints_passed: int  # forward passes this step (0 or more)
    crashed: bool
    stalled: bool  # STALL_LIMIT steps without a pass
    # From the car's front to the checkpoint active at the end of the step.
    checkpoint_distance: float
    # Signed angle in radians, wrapped to [-pi, pi), from the car's heading
    # to the direction of that checkpoint (0: pointing straight at it).
    checkpoint_heading_error: float
    # Shared track signals (game/track_signals.py), at the end of the step.
    # Track progress along the centreline, px, cumulative across laps.
    track_progress: float
    # Its change this step, px (negative when going backwards).
    track_progress_delta: float
    # Signed distance from the centreline ÷ local half-width: 0 at the
    # centre, about ±1 at a wall, positive to the right of travel on screen.
    lane_offset: float
    # Signed angle in radians, wrapped to [-pi, pi), from the car's heading
    # to the centreline tangent (0: driving along the centreline).
    centreline_heading_error: float
    # Wall time-to-collision in steps from the front rays, after the step
    # (track_signals.wall_ttc); None when no front ray hits a wall the car
    # is closing on.
    wall_ttc: Optional[float]

    @property
    def episode_over(self):
        return self.crashed or self.stalled


def total(components, factors=()):
    """Sum of the components in their order, added one at a time, leaving
    out the names in `factors` (a design's FACTORS).

    The order is part of a design's definition: float addition isn't
    associative, so this is what makes "components sum to the reward" hold
    exactly and keeps D1 bit-identical to the pre-refactor reward.
    """
    reward = 0.0
    for name, value in components.items():
        if name not in factors:
            reward += value
    return reward


class RewardDesign:
    """Base class for a reward design.

    Subclasses set ID, COMPONENTS (component names, in summation order),
    CONFIGS (named configs: plain mappings of constants, one of them
    "default"), and implement `components`. A design may keep per-episode
    state; `reset` is called before every episode.

    FACTORS names the components that are multiplicative factors already
    applied inside another component (D5's gates), reported for logging but
    not added to the reward; the episode log records their per-step mean
    rather than their sum. Every other component is added.
    """
    ID: str = ""
    COMPONENTS: Tuple[str, ...] = ()
    FACTORS: Tuple[str, ...] = ()
    CONFIGS: Mapping[str, Mapping[str, float]] = {}
    # None: the agent learns from the scalar reward (DDQNAgent). Otherwise
    # ((channel, (component, ...)), ...): the agent learns one reward per
    # channel, each the sum of its components, in this order (D6).
    CHANNELS: Optional[Tuple[Tuple[str, Tuple[str, ...]], ...]] = None

    def __init__(self, config: Mapping[str, float]):
        default = self.CONFIGS[DEFAULT_CONFIG]
        unknown = set(config) - set(default)
        missing = set(default) - set(config)
        if unknown or missing:
            raise ValueError(
                f"{self.ID} config: unknown {sorted(unknown)}, "
                f"missing {sorted(missing)}")
        self.config = dict(config)

    def reset(self):
        """Start of an episode."""

    def components(self, snapshot: StepSnapshot) -> "dict[str, float]":
        """This step's reward components, keyed by COMPONENTS, in order."""
        raise NotImplementedError

    def step(self, snapshot: StepSnapshot):
        """(reward, components) for one step;
        reward == total(components, FACTORS)."""
        components = self.components(snapshot)
        return total(components, self.FACTORS), components

    def channel_rewards(self, components):
        """The per-channel rewards the agent stores for this step's
        components, in CHANNELS order (None for a single-channel design)."""
        if self.CHANNELS is None:
            return None
        return tuple(total({name: components[name] for name in names})
                     for _, names in self.CHANNELS)


def severity_terminal(s, base, severity):
    """The terminal penalty D2–D5 share: -(base + severity·(v/max_vel)²) on
    a crash, -base on a stall (no impact, so not scaled by speed), 0
    otherwise. A step that both crashes and stalls is a crash."""
    if s.crashed:
        return -(base + severity * (s.after.vel / s.max_vel) ** 2)
    if s.stalled:
        return -base
    return 0.0


def _designs():
    from .d1 import D1
    from .d2 import D2
    from .d3 import D3
    from .d4 import D4
    from .d5 import D5
    from .d6 import D6
    return {design.ID: design for design in (D1, D2, D3, D4, D5, D6)}


def design_ids() -> List[str]:
    return sorted(_designs())


def resolve(design_id: Optional[str], config_name: Optional[str]):
    """(design class, config name, config) for the given selection; None
    picks the default. Raises ValueError for an unknown design or config."""
    design_id = (design_id or DEFAULT_DESIGN).upper()
    config_name = config_name or DEFAULT_CONFIG
    designs = _designs()
    if design_id not in designs:
        raise ValueError(f"unknown reward design {design_id!r}; "
                         f"expected one of {', '.join(sorted(designs))}")
    design = designs[design_id]
    if config_name not in design.CONFIGS:
        raise ValueError(f"unknown config {config_name!r} for {design_id}; "
                         f"expected one of {', '.join(sorted(design.CONFIGS))}")
    return design, config_name, dict(design.CONFIGS[config_name])
