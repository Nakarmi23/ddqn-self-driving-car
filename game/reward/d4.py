"""D4: risk-aware weighted sum (axis B, anticipatory against reactive
safety; spec #26).

Per step: D2's progress (track progress ÷ max_vel)
  − W_TTC·(−log max(0.1, min(TTC/TTC_MAX, 1)))
  − W_LANE·|lane offset|,
where TTC is the shared wall TTC in steps (game/track_signals.py). When TTC
is undefined (no front ray hits a wall the car is closing on) there is no
TTC penalty. Terminal: D2's, -(CRASH_BASE + CRASH_SEVERITY·(v/max_vel)²) on
a crash and -CRASH_BASE on a stall (`game.reward.severity_terminal`).

Rescaling of the literature into this track's units (px, steps):

- TTC penalty. Abouelazm et al. 2025, Eq. (16):
  P = −log[max(0.1, min(TTC/TTC_max, 1))], with TTC in seconds against
  other vehicles. Here TTC is against walls, from the five front rays, and
  is counted in steps: TTC_MAX is a number of steps, swept directly
  (spec #26: {3, 8}), not converted from the 3 s (Li & Czarnecki) or 7 s
  (Zhu et al.) of the literature, since a step has no fixed duration in
  seconds here. At top speed the rays (90–130 px) can't see a TTC above
  about 130 ÷ 15 ≈ 9 steps, and the side rays' reach is already below
  TTC_MAX = 8 at that speed (e.g. 100 ÷ (15·cos 20°) ≈ 7.1), so a wall
  entering one of them can switch the penalty on at a small non-zero value
  rather than from 0. At lower speeds TTC can be far above 9. The 0.1
  floor caps the penalty at W_TTC·log(10) ≈ 2.3·W_TTC per step.
- W_TTC. Abouelazm's Eq. (17) weights the risk term against progress;
  progress here is at most 1 per step, so W_TTC = 0.1 (sweep {0.1, 0.5})
  makes the worst risk step cost about a quarter of a full-speed step of
  progress (≈ 1.15 at 0.5).
- Lane penalty. Fuchs et al. 2021 / CaRL penalise the distance from the
  lane centre; here lane offset is already ÷ local half-width, so it is
  about 1 at a wall and W_LANE = 0.1 (fixed by the spec) costs at most a
  tenth of a full-speed step of progress.
- Terminal and progress: D2's (see game/reward/d2.py), with its constants
  until D2's tuning sweep selects them.
"""
import math

from . import DEFAULT_CONFIG, RewardDesign, severity_terminal
from .d2 import DEFAULT as D2_DEFAULT

TTC_FLOOR = 0.1  # min(TTC/TTC_MAX, 1) is clamped up to this (Eq. 16)

DEFAULT = {
    "TTC_MAX": 8.0,  # steps; no penalty at or above it
    "W_TTC": 0.1,  # weight of the −log TTC penalty
    "W_LANE": 0.1,  # weight of |lane offset|
    "CRASH_BASE": D2_DEFAULT["CRASH_BASE"],  # D2's terminal
    "CRASH_SEVERITY": D2_DEFAULT["CRASH_SEVERITY"],
}


def ttc_penalty(ttc, ttc_max):
    """−log max(0.1, min(TTC/TTC_max, 1)): 0 when TTC is undefined (None) or
    at least ttc_max, growing as TTC shrinks, at most log(10)."""
    if ttc is None:
        return 0.0
    return -math.log(max(TTC_FLOOR, min(ttc / ttc_max, 1.0)))


class D4(RewardDesign):
    ID = "D4"
    COMPONENTS = ("progress", "ttc", "lane", "terminal")
    CONFIGS = {DEFAULT_CONFIG: DEFAULT}

    def components(self, s):
        c = self.config
        return {
            "progress": s.track_progress_delta / s.max_vel,
            "ttc": -c["W_TTC"] * ttc_penalty(s.wall_ttc, c["TTC_MAX"]),
            "lane": -c["W_LANE"] * abs(s.lane_offset),
            "terminal": severity_terminal(
                s, c["CRASH_BASE"], c["CRASH_SEVERITY"]),
        }
