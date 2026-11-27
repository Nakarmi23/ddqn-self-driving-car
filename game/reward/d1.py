"""D1: the progress-led reward of ADR 0001, the comparison's baseline.

Per step: checkpoint progress (distance closed toward the active checkpoint
÷ max_vel, clipped to ±PROGRESS_CLIP), CHECKPOINT_BONUS per pass, speed
toward the checkpoint and alignment shaping, a time cost, and a penalty for
rays closer than WALL_PENALTY_THRESHOLD px. Terminal, on crash or stall:
-(CRASH_PENALTY_BASE + |v|). See docs/adr/0001-progress-led-reward.md.

The constants are already in this track's units (px, px/step, steps), so
nothing is rescaled. The default config is the reward the project trained
with before reward designs existed; tests/test_d1_golden_trace.py holds it
to that, bit for bit.
"""
import math

from . import DEFAULT_CONFIG, RewardDesign

_ALIGNMENT_WEIGHT = 0.04

DEFAULT = {
    "CRASH_PENALTY_BASE": 50,
    "CHECKPOINT_BONUS": 100,
    "SPEED_WEIGHT": 0.1,  # on speed toward the checkpoint (zero-mean)
    "ALIGNMENT_WEIGHT": _ALIGNMENT_WEIGHT,  # alignment has mean 0.5 for a random heading
    # Equals the mean alignment shaping for a random heading, so aimless
    # driving nets ~0 instead of a survival bonus. Kept small so a stall
    # (STALL_LIMIT * TIME_COST + crash penalty, ~-70) costs about the same as
    # crashing (-50..-65); a larger cost made crashing the cheaper way out
    # once stuck.
    "TIME_COST": _ALIGNMENT_WEIGHT * 0.5,
    "PROGRESS_CLIP": 1.0,
    "WALL_PENALTY_THRESHOLD": 20,  # px
    "WALL_PENALTY_WEIGHT": 0.5,
}


class D1(RewardDesign):
    ID = "D1"
    # Summation order (game.reward.total); it reproduces the pre-refactor
    # order of operations exactly.
    COMPONENTS = ("speed", "alignment", "time_cost", "wall_proximity",
                  "progress", "checkpoint_bonus", "terminal")
    CONFIGS = {DEFAULT_CONFIG: DEFAULT}

    def __init__(self, config):
        super().__init__(config)
        self._prev_distance = None

    def reset(self):
        self._prev_distance = None

    def components(self, s):
        c = self.config
        error = s.checkpoint_heading_error
        # Positive driving at the checkpoint, negative driving away, ~0 on
        # average when circling.
        speed_toward = (s.after.vel / s.max_vel) * math.cos(error)
        # 1 when pointing at the checkpoint, 0 when pointing directly away.
        alignment = 1 - abs(error) / math.pi
        terminal = (-(c["CRASH_PENALTY_BASE"] + abs(s.after.vel))
                    if s.episode_over else 0.0)
        return {
            "speed": c["SPEED_WEIGHT"] * speed_toward,
            "alignment": c["ALIGNMENT_WEIGHT"] * alignment,
            "time_cost": -c["TIME_COST"],
            "wall_proximity": self._wall_proximity(s.ray_hits),
            "progress": self._progress(s),
            "checkpoint_bonus": c["CHECKPOINT_BONUS"] * s.checkpoints_passed,
            "terminal": terminal,
        }

    def _progress(self, s):
        """Distance closed this step toward the checkpoint that was active
        at its start, ÷ max_vel, so full speed straight at it earns ~+1.
        Summed over a segment it equals the distance covered, however slowly
        it was driven.

        On a pass step the remaining distance counts as fully closed, even
        if the car is already past the line and moving away from it. The
        baseline then becomes the distance to the new active checkpoint, so
        the next step measures only its own movement (issue #14). The first
        step of an episode has no baseline and earns 0.
        """
        distance = 0.0 if s.checkpoints_passed else s.checkpoint_distance
        if self._prev_distance is None:
            self._prev_distance = distance
        progress = (self._prev_distance - distance) / s.max_vel
        self._prev_distance = s.checkpoint_distance
        clip = self.config["PROGRESS_CLIP"]
        return max(min(progress, clip), -clip)

    def _wall_proximity(self, ray_hits):
        """Stronger the closer a ray's hit is, for hits under the threshold."""
        threshold = self.config["WALL_PENALTY_THRESHOLD"]
        weight = self.config["WALL_PENALTY_WEIGHT"]
        penalty = 0.0
        for distance, length in ray_hits:
            normalized = distance / length
            if normalized < threshold / length:
                penalty -= (1.0 - normalized) * weight
        return penalty
