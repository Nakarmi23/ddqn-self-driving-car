"""D5: multiplicative safety gate (axis C, product against D4's sum;
spec #26).

Per step, with p = D2's progress (track progress ÷ max_vel):
  max(p, 0)·g_safe·g_lane + min(p, 0),
  g_safe = max(GATE_EPSILON, min(TTC/TTC_MAX, 1)), 1 when TTC is undefined,
  g_lane = max(GATE_EPSILON, 1 − |lane offset|) with LANE_GATE on, else 1.
TTC and lane offset are the shared signals D4 reads (game/track_signals.py),
and TTC_MAX is the same config key as D4's, in steps (inherited from D4's
selected config by the runner). Terminal: D2's,
-(CRASH_BASE + CRASH_SEVERITY·(v/max_vel)²) on a crash and -CRASH_BASE on a
stall (`game.reward.severity_terminal`).

Only forward progress is gated: a low gate must not soften the penalty for
going backwards (docs/research/reward-papers.md, D5 risk (i)), so backward
progress costs the same whatever the gates.

Components: "progress" (the gated progress above, what is added),
"safety_gate" and "lane_gate" (the gates, FACTORS: logged, as per-step
means over every step of the episode in the episode log, steps where a gate
has no effect included, but not added) and "terminal".

While TTC is below TTC_MAX the gated forward progress hardly depends on
speed: TTC ≈ distance ÷ speed, so p·g_safe ≈ distance ÷ (max_vel·TTC_MAX).
Near a wall the gate pays for distance from it, not for braking; slowing
down is rewarded only through the terminal's speed² crash term. This is the
spec's form, kept as is so D5 differs from D4 only in sum against product.

Rescaling of the literature into this track's units (px, steps):

- Gate form. Jaeger et al., CaRL 2025, Eq. (1): route-completion progress
  times soft factors in [0, 1], with a lane-centre factor going 1 → 0 at the
  lane marking. Here lane offset is already ÷ local half-width, so
  1 − |lane offset| is 1 on the centreline and 0 at a wall: CaRL's lane
  factor with the wall as the marking. Their TTC factor is a fixed 0.5 on a
  violation; D5 uses the continuous min(TTC/TTC_MAX, 1) instead, the ratio
  inside D4's −log so the two designs differ only in sum against product.
- ε floor. Mysore et al. 2021, Eq. (8), add ε to each factor so a zero term
  doesn't flatten Q-differences. Here the gate is clamped up to GATE_EPSILON
  (swept {0.05, 0.2}), so the worst-gated full-speed step still pays
  ε² of progress (0.0025 to 0.04 with both gates at the floor).
- TTC_MAX is in steps, swept by D4 (see game/reward/d4.py), not converted
  from seconds.
- Progress and terminal: D2's (see game/reward/d2.py), with its constants
  until D2's tuning sweep selects them. With both gates at 1, D5's reward is
  D2's.
"""
from . import DEFAULT_CONFIG, RewardDesign, severity_terminal
from .d2 import DEFAULT as D2_DEFAULT
from .d4 import DEFAULT as D4_DEFAULT

DEFAULT = {
    "GATE_EPSILON": 0.05,  # floor of each gate
    "LANE_GATE": True,  # False: g_lane = 1
    "TTC_MAX": D4_DEFAULT["TTC_MAX"],  # steps; g_safe = 1 at or above it
    "CRASH_BASE": D2_DEFAULT["CRASH_BASE"],  # D2's terminal
    "CRASH_SEVERITY": D2_DEFAULT["CRASH_SEVERITY"],
}


def safety_gate(ttc, ttc_max, epsilon):
    """max(ε, min(TTC/TTC_max, 1)), 1 when TTC is undefined (None)."""
    if ttc is None:
        return 1.0
    return max(epsilon, min(ttc / ttc_max, 1.0))


def lane_gate(lane_offset, epsilon):
    """max(ε, 1 − |lane offset|)."""
    return max(epsilon, 1.0 - abs(lane_offset))


class D5(RewardDesign):
    ID = "D5"
    COMPONENTS = ("progress", "safety_gate", "lane_gate", "terminal")
    FACTORS = ("safety_gate", "lane_gate")
    CONFIGS = {DEFAULT_CONFIG: DEFAULT}

    def __init__(self, config):
        super().__init__(config)
        c = self.config
        # Overrides arrive as JSON (REWARD_CONSTANTS, the runner's
        # grids.json): a "false" string would be truthy and switch the lane
        # gate on.
        if not isinstance(c["LANE_GATE"], bool):
            raise ValueError(f"D5 config: LANE_GATE must be true or false, "
                             f"not {c['LANE_GATE']!r}")
        if not c["TTC_MAX"] > 0:
            raise ValueError(f"D5 config: TTC_MAX must be > 0, "
                             f"not {c['TTC_MAX']!r}")
        if not 0 <= c["GATE_EPSILON"] <= 1:
            raise ValueError(f"D5 config: GATE_EPSILON must be in [0, 1], "
                             f"not {c['GATE_EPSILON']!r}")

    def components(self, s):
        c = self.config
        epsilon = c["GATE_EPSILON"]
        g_safe = safety_gate(s.wall_ttc, c["TTC_MAX"], epsilon)
        g_lane = lane_gate(s.lane_offset, epsilon) if c["LANE_GATE"] else 1.0
        progress = s.track_progress_delta / s.max_vel
        return {
            "progress": max(progress, 0.0) * g_safe * g_lane
            + min(progress, 0.0),
            "safety_gate": g_safe,
            "lane_gate": g_lane,
            "terminal": severity_terminal(
                s, c["CRASH_BASE"], c["CRASH_SEVERITY"]),
        }
