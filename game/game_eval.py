"""Scoring for greedy evaluation episodes (issue #10), and evaluation
protocol v1 for comparison runs (issue #29)."""
import random
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class EvalResult:
    """Aggregate of one evaluation round of greedy episodes."""
    mean_reward: float
    mean_checkpoints: float
    min_checkpoints: int
    mean_laps: float
    min_laps: int


def laps_completed(checkpoints_passed, num_checkpoints):
    """Full laps in an episode that passed `checkpoints_passed` checkpoints.

    The spawn sits behind checkpoint 0 (see game/game_spawn.py), so the
    first pass only crosses the start line; each lap after it is
    `num_checkpoints` more passes, ending back on checkpoint 0.
    """
    return max(checkpoints_passed - 1, 0) // num_checkpoints


def summarize(episodes, num_checkpoints):
    """EvalResult for `episodes`, a non-empty list of
    (reward, checkpoints_passed) pairs."""
    rewards = [reward for reward, _ in episodes]
    checkpoints = [passed for _, passed in episodes]
    laps = [laps_completed(passed, num_checkpoints) for passed in checkpoints]
    n = len(episodes)
    return EvalResult(
        mean_reward=sum(rewards) / n,
        mean_checkpoints=sum(checkpoints) / n,
        min_checkpoints=min(checkpoints),
        mean_laps=sum(laps) / n,
        min_laps=min(laps))


def is_better(result, best):
    """Whether `result` beats `best` (None: nothing saved yet).

    Judged by checkpoints passed, the mean first and then the worst
    episode; laps follow from checkpoints. Shaped reward is ignored, since
    its scale changes whenever reward shaping is retuned.
    """
    if best is None:
        return True
    return ((result.mean_checkpoints, result.min_checkpoints)
            > (best.mean_checkpoints, best.min_checkpoints))


def meets_lap_target(result, laps):
    """Whether every evaluation episode completed at least `laps` laps."""
    return result.min_laps >= laps


# --- Evaluation protocol v1 (issue #29, ADR 0002) ---------------------------
#
# Comparison runs (a reward design chosen at launch) are evaluated on a fixed
# protocol, so every run faces the same starts and distance. Changing any
# constant below invalidates earlier runs' outcomes: bump PROTOCOL_VERSION.

PROTOCOL_VERSION = 1
ROUND_EVERY_STEPS = 50_000  # learning steps between evaluation rounds
NUM_STARTS = 10
EVAL_SEED = 20261127  # fixed for every run, whatever its own SEED
START_POSITION_JITTER = 5.0  # px, uniform on x and on y
START_ROTATION_JITTER = 5.0  # degrees, uniform
LAP_TARGET = 3  # an evaluation episode succeeds once it completes this many laps
MAX_START_DRAWS = 1000  # per start, before giving up on the track's spawn

TERMINATION_SUCCESS = "success"
TERMINATION_CRASH = "crash"
TERMINATION_STALL = "stall"
TERMINATION_TRUNCATION = "truncation"

# Components of the 9-action grid (Game._apply_action): steering -1 left,
# +1 right; throttle +1 accelerate, -1 reverse; 0 neither.
ACTION_STEERING = (0, 0, 0, -1, 1, -1, 1, -1, 1)
ACTION_THROTTLE = (0, 1, -1, 0, 0, 1, 1, -1, -1)


def evaluation_starts(x, y, rotation, is_valid, count=NUM_STARTS,
                      seed=EVAL_SEED):
    """`count` (x, y, rotation) starts jittered around the spawn
    (x, y, rotation in degrees), drawn in order from `seed`. A draw that
    `is_valid(x, y, rotation)` rejects is redrawn, so the list depends only
    on the seed and the track. Raises ValueError if a start can't be found."""
    rng = random.Random(seed)
    starts = []
    while len(starts) < count:
        for _ in range(MAX_START_DRAWS):
            start = (
                x + rng.uniform(-START_POSITION_JITTER, START_POSITION_JITTER),
                y + rng.uniform(-START_POSITION_JITTER, START_POSITION_JITTER),
                rotation + rng.uniform(-START_ROTATION_JITTER,
                                       START_ROTATION_JITTER))
            if is_valid(*start):
                starts.append(start)
                break
        else:
            raise ValueError(
                f"no valid evaluation start in {MAX_START_DRAWS} draws around "
                f"({x}, {y}, {rotation} deg)")
    return starts


def _reversals(components):
    """Sign flips between consecutive non-zero values."""
    flips, last = 0, 0
    for value in components:
        if value:
            if last and value != last:
                flips += 1
            last = value
    return flips


def comfort_rates(actions):
    """(action-change, steering-reversal, throttle-reversal) rates per 100
    steps of the action sequence. A reversal is a left<->right (or
    accelerate<->reverse) flip of the action's component, with any number of
    neutral steps in between."""
    if not actions:
        return 0.0, 0.0, 0.0
    changes = sum(a != b for a, b in zip(actions, actions[1:]))
    steering = _reversals(ACTION_STEERING[a] for a in actions)
    throttle = _reversals(ACTION_THROTTLE[a] for a in actions)
    per_100 = 100.0 / len(actions)
    return changes * per_100, steering * per_100, throttle * per_100


def lap_times(start_line_steps):
    """Steps between consecutive start-line passes, given the step of each."""
    return tuple(b - a for a, b in zip(start_line_steps, start_line_steps[1:]))


def completion(checkpoints_passed, num_checkpoints, laps=LAP_TARGET):
    """Fraction of a `laps`-lap evaluation episode covered: passes after the
    start line over the passes `laps` laps take, at most 1."""
    passes = max(checkpoints_passed - 1, 0)
    return min(passes / (laps * num_checkpoints), 1.0)


@dataclass(frozen=True)
class EpisodeOutcome:
    """Driving outcome of one evaluation episode; no reward design's reward
    in it, except `reward`, which is only comparable within a design."""
    termination: str
    steps: int
    reward: float
    checkpoints_passed: int
    laps: int
    completion: float
    lap_times: Tuple[int, ...]
    mean_speed: float  # |v|, px/step
    max_speed: float
    min_ray_distance: float  # normalised (hit distance / ray length)
    action_change_rate: float  # per 100 steps
    steering_reversal_rate: float
    throttle_reversal_rate: float


def episode_outcome(termination, reward, checkpoints_passed, num_checkpoints,
                    actions, speeds, min_ray_distance, start_line_steps):
    """EpisodeOutcome from what an evaluation episode recorded: its actions
    and |v| per step, and the step of each start-line pass."""
    steps = len(actions)
    action_change, steering, throttle = comfort_rates(actions)
    return EpisodeOutcome(
        termination=termination,
        steps=steps,
        reward=reward,
        checkpoints_passed=checkpoints_passed,
        laps=laps_completed(checkpoints_passed, num_checkpoints),
        completion=completion(checkpoints_passed, num_checkpoints),
        lap_times=lap_times(start_line_steps),
        mean_speed=sum(speeds) / steps if steps else 0.0,
        max_speed=max(speeds, default=0.0),
        min_ray_distance=min_ray_distance,
        action_change_rate=action_change,
        steering_reversal_rate=steering,
        throttle_reversal_rate=throttle)


@dataclass(frozen=True)
class RoundOutcome:
    """Summary of one evaluation round of EpisodeOutcomes. `mean_lap_time`
    pools every completed lap of the round; None if none was completed."""
    episodes: int
    crash_rate: float
    stall_rate: float
    success_rate: float
    mean_completion: float
    min_completion: float
    mean_lap_time: Optional[float]
    mean_checkpoints: float
    mean_laps: float
    mean_speed: float
    max_speed: float
    min_ray_distance: float
    action_change_rate: float
    steering_reversal_rate: float
    throttle_reversal_rate: float
    mean_reward: float


def summarize_round(outcomes):
    """RoundOutcome of a non-empty list of EpisodeOutcomes; every field but
    the rates, `min_completion` and `mean_lap_time` is a mean over episodes."""
    n = len(outcomes)

    def rate(termination):
        return sum(o.termination == termination for o in outcomes) / n

    def mean(field):
        return sum(getattr(o, field) for o in outcomes) / n

    laps = [t for o in outcomes for t in o.lap_times]
    return RoundOutcome(
        episodes=n,
        crash_rate=rate(TERMINATION_CRASH),
        stall_rate=rate(TERMINATION_STALL),
        success_rate=rate(TERMINATION_SUCCESS),
        mean_completion=mean("completion"),
        min_completion=min(o.completion for o in outcomes),
        mean_lap_time=sum(laps) / len(laps) if laps else None,
        mean_checkpoints=mean("checkpoints_passed"),
        mean_laps=mean("laps"),
        mean_speed=mean("mean_speed"),
        max_speed=mean("max_speed"),
        min_ray_distance=mean("min_ray_distance"),
        action_change_rate=mean("action_change_rate"),
        steering_reversal_rate=mean("steering_reversal_rate"),
        throttle_reversal_rate=mean("throttle_reversal_rate"),
        mean_reward=mean("reward"))
