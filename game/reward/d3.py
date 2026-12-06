"""D3: velocity tracking, a behaviour proxy (axis A against D2's outcome
reward; spec #26).

Per step: β_h·(v/max_vel)·cos(ψ) − β_ct·|lane offset|, where v is the car's
signed velocity after the step, ψ the heading error against the centreline
tangent and the lane offset the shared signal of game/track_signals.py
(0 on the centreline, about ±1 at a wall). The target speed is fixed at
max_vel, so the tracking term peaks at β_h for full speed along the tangent
and is negative when the car drives backwards, whether it reverses or faces
the wrong way. Terminal: D2's (`game.reward.severity_terminal`), with D2's
constants, so the D2/D3 comparison changes only the dense term.

Rescaling of the literature into this track's units (px, steps):

- Tracking term. Evans et al. 2023 (RA-L), Eq. (4): (v_t/v_max)·cos ψ − d_c;
  Evans et al. 2021, Eq. (3): β_h·V_t·cos θ − β_ct·d_c with β_h = 0.04 per
  m/s. Here the speed is in px/step with no physical scale, so it is
  normalised by max_vel (15 px/step) as in the 2023 form and β_h is the
  reward per step at full speed along the centreline. β_h = 1 matches D2's
  progress at full speed (1 per step), so D2's terminal keeps the same
  weight relative to the dense term; the sweep covers β_h ∈ {0.5, 1}.
- Lane term. Both papers penalise the cross-track distance d_c in metres
  (Evans 2021: β_ct/β_h = 0.1 per m against speeds of a few m/s). Our
  centreline sits in a corridor of varying width, so d_c is taken as the
  lane offset (px ÷ local half-width, as Toromanoff et al. normalise by
  D_max), which is dimensionless and about 1 at a wall. β_ct = 0.1 keeps
  Evans 2021's ratio: driving along a wall costs a tenth of the full-speed
  tracking reward. The sweep covers β_ct ∈ {0.1, 0.5}.
- Terminal. Not swept: λ and η are D2's selected constants (shared
  constants are fixed upstream, spec #26).
"""
import math

from . import DEFAULT_CONFIG, RewardDesign, severity_terminal
from .d2 import DEFAULT as D2_DEFAULT

DEFAULT = {
    "HEADING_WEIGHT": 1.0,  # β_h: tracking reward at full speed on the tangent
    "CROSS_TRACK_WEIGHT": 0.1,  # β_ct: per unit of |lane offset|
    "CRASH_BASE": D2_DEFAULT["CRASH_BASE"],  # D2's λ
    "CRASH_SEVERITY": D2_DEFAULT["CRASH_SEVERITY"],  # D2's η
}


class D3(RewardDesign):
    ID = "D3"
    COMPONENTS = ("tracking", "lane", "terminal")
    CONFIGS = {DEFAULT_CONFIG: DEFAULT}

    def components(self, s):
        c = self.config
        speed = s.after.vel / s.max_vel
        return {
            "tracking": c["HEADING_WEIGHT"] * speed
            * math.cos(s.centreline_heading_error),
            "lane": -c["CROSS_TRACK_WEIGHT"] * abs(s.lane_offset),
            "terminal": severity_terminal(
                s, c["CRASH_BASE"], c["CRASH_SEVERITY"]),
        }
