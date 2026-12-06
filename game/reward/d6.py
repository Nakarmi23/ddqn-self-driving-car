"""D6: thresholded lexicographic DDQN (axis C, priorities against
weights; spec #26, issue #34).

D6 is the only design whose learner differs: it trains
`ai.lexicographic_agent.LexicographicDDQNAgent`, which keeps one Q-head
per reward channel and ranks them (Li & Czarnecki, AAMAS 2019). This module
gives the two channels it learns from:

- safety: -1 on a crash or a stall, 0 otherwise. Terminal only, so it is
  not a path objective, the documented failure case of thresholded
  lexicographic Q-learning (Tercan & Prabhu, Sec. 4.1; see
  docs/research/reward-papers.md, D6).
- progress: D2's per-step term (track progress ÷ max_vel) plus D2's
  terminal penalty, with D2's constants (inherited from D2's selection in
  the sweep).

TAU is the safety threshold τ the agent clips Q_safe at: an action is
admissible when min(τ, Q_safe) is maximal. With a terminal-only -1 reward,
Q_safe(s, a) ≈ -γ^k for a crash k steps ahead, so τ = -0.2 (Li &
Czarnecki's training value, used as the default) treats a crash about
ln(0.2)/ln(0.99) ≈ 160 steps away as safe enough, and the sweep covers
τ ∈ {-0.05, -0.1, -0.2, -0.4} (≈ 300, 230, 160 and 90 steps). Their
τ was hand-tuned for a −1 collision reward too, so it needs no rescaling.

The scalar reward (logged per episode, never compared across designs) is
the sum of all three components: safety + progress + terminal. The agent
never sees it; it learns from `channel_rewards()`.
"""
from . import DEFAULT_CONFIG, RewardDesign, severity_terminal
from .d2 import DEFAULT as D2_DEFAULT

DEFAULT = {
    "TAU": -0.2,  # safety threshold on Q_safe
    # D2's terminal, part of the progress channel.
    "CRASH_BASE": D2_DEFAULT["CRASH_BASE"],
    "CRASH_SEVERITY": D2_DEFAULT["CRASH_SEVERITY"],
}


class D6(RewardDesign):
    ID = "D6"
    COMPONENTS = ("safety", "progress", "terminal")
    CONFIGS = {DEFAULT_CONFIG: DEFAULT}
    # Reward channels the agent learns, in head order, and the components
    # each one sums.
    CHANNELS = (("safety", ("safety",)),
                ("progress", ("progress", "terminal")))

    @property
    def threshold(self):
        return self.config["TAU"]

    def components(self, s):
        c = self.config
        return {
            "safety": -1.0 if s.episode_over else 0.0,
            "progress": s.track_progress_delta / s.max_vel,
            "terminal": severity_terminal(
                s, c["CRASH_BASE"], c["CRASH_SEVERITY"]),
        }
