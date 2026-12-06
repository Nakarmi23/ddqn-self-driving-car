"""D2: continuous track progress with a severity-scaled terminal penalty
(axis A against D1's checkpoint bonus; spec #26).

Per step: track progress ÷ max_vel, the change in the car's cumulative arc
length along the centreline (game/track_signals.py), and nothing else.
Terminal: -(CRASH_BASE + CRASH_SEVERITY·(v/max_vel)²) on a crash and
-CRASH_BASE on a stall (`game.reward.severity_terminal`, shared by D2–D5).

Rescaling of the literature into this track's units (px, steps):

- Progress. Abouelazm et al. 2025, Eq. (18): d_traveled / (v_max·Δt);
  Fuchs et al. 2021 use centreline progress in metres. Here distance is px
  along the centreline and Δt is one step, so the divisor is max_vel
  (15 px/step): driving the centreline at full speed earns 1 per step, and
  one lap of template5 (≈2609 px of centreline) is worth ≈174 in total
  whatever the speed. Backward progress is negative, so reversing to farm
  progress gains nothing.
- Terminal. Chae et al., Eq. (8): -(η·v² + λ) on collision, λ = 100,
  η = 0.01 with v in m/s, so η/λ = 10⁻⁴ per (m/s)². Our speed is in
  px/step with no physical scale, so it is normalised by max_vel and η
  becomes the extra penalty of a full-speed crash in reward units; η/λ is
  then a dimensionless ratio of that extra to the fixed part. λ is rescaled
  to the progress units above rather than taken as 100: Chae's λ is
  ≈ 10³ times a typical step reward there, here λ = 10 is about 6 % of a lap
  of progress, so a crash costs a few seconds of driving and not the lap.
  The tuning sweep (spec #26) covers λ ∈ {10, 30} × η/λ ∈ {0.25, 1}.
- A stall has no impact speed, so it costs λ only.
"""
from . import DEFAULT_CONFIG, RewardDesign, severity_terminal

DEFAULT = {
    "CRASH_BASE": 10.0,  # λ: fixed part, on crash and stall
    "CRASH_SEVERITY": 10.0,  # η: extra at a full-speed crash, ∝ (v/max_vel)²
}


class D2(RewardDesign):
    ID = "D2"
    COMPONENTS = ("progress", "terminal")
    CONFIGS = {DEFAULT_CONFIG: DEFAULT}

    def components(self, s):
        c = self.config
        return {
            "progress": s.track_progress_delta / s.max_vel,
            "terminal": severity_terminal(
                s, c["CRASH_BASE"], c["CRASH_SEVERITY"]),
        }
