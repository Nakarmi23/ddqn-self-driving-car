"""D1 reproduces the reward the training loop computed before the reward
design interface existed (issue #28), step for step.

tests/data/d1_golden_trace.json was recorded from the pre-refactor code
(commit 336efb0) with `python -m tests.test_d1_golden_trace --record`. The
trace covers warm-up only, where actions come from numpy's seeded generator
and not the network, so it is the same on CPU, CUDA and MPS. A short
STALL_LIMIT makes stalls appear next to crashes and checkpoint passes.
"""
import json
import os
import sys
from unittest import mock

from tests import require_training_stack

require_training_stack()

from tests.test_run_isolation import SeededGameTestCase  # noqa: E402

TRACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "data", "d1_golden_trace.json")
SEED = 0
STEPS = 20_000
STALL_LIMIT = 300


class _TraceComplete(Exception):
    pass


def record_trace(make_run, on_game=None):
    """(reward, done) of every stored transition of a seeded headless run
    of STEPS warm-up steps. `make_run(run_dir, seed)` builds the Game;
    `on_game(game)`, if given, sees it before the run starts."""
    game = make_run("trace_run", SEED)
    if on_game is not None:
        on_game(game)
    game.STALL_LIMIT = STALL_LIMIT
    game.MAX_STEPS_PER_EPISODE = 3000
    game.agent.WARMUP_TRANSITIONS = 10 ** 9  # random actions throughout
    trace = []
    store = game.agent.store_experience

    def record(state, action, reward, next_state, done):
        trace.append([reward, bool(done)])
        store(state, action, reward, next_state, done)
        if len(trace) >= STEPS:
            raise _TraceComplete

    game.agent.store_experience = record
    with mock.patch("builtins.print"):
        try:
            while True:
                game._run_episode()
        except _TraceComplete:
            pass
    return trace


class D1GoldenTraceTest(SeededGameTestCase):

    def test_d1_reproduces_the_pre_refactor_reward_trace(self):
        with open(TRACE_PATH, encoding="utf-8") as f:
            golden = json.load(f)
        steps = []

        def check_components(game):
            # Every step: D1 reports its components, and they add up (in
            # their order) to exactly the reward it returns.
            step = game.reward_design.step

            def checked(snapshot):
                value, components = step(snapshot)
                total = 0.0
                for name in game.reward_design.COMPONENTS:
                    total += components[name]
                self.assertEqual(tuple(components),
                                 game.reward_design.COMPONENTS)
                self.assertEqual(value, total)
                steps.append(value)
                return value, components
            game.reward_design.step = checked

        trace = record_trace(self.make_run, check_components)

        self.assertEqual(steps, [reward for reward, _ in trace])
        self.assertEqual(len(trace), len(golden))
        for step, ((reward, done), (golden_reward, golden_done)) in (
                enumerate(zip(trace, golden))):
            # done exactly; the reward to within float noise, since libm's
            # last bit differs between platforms (macOS vs the Windows
            # recording drift by ~1e-15). A real port change shows as far
            # more than 1e-9.
            self.assertEqual(done, golden_done, f"step {step}")
            self.assertAlmostEqual(reward, golden_reward, delta=1e-9,
                                   msg=f"step {step}")
        # The trace exercises every kind of step D1 rewards differently.
        rewards = [reward for reward, _ in golden]
        self.assertTrue(any(reward > 50 for reward in rewards))  # a pass
        self.assertGreater(sum(done for _, done in golden), 10)


def _record():
    case = D1GoldenTraceTest("test_d1_reproduces_the_pre_refactor_reward_trace")
    case.setUp()
    try:
        trace = record_trace(case.make_run)
    finally:
        case.tearDown()
        case.doCleanups()
    os.makedirs(os.path.dirname(TRACE_PATH), exist_ok=True)
    with open(TRACE_PATH, "w", encoding="utf-8") as f:
        json.dump(trace, f)
        f.write("\n")
    print(f"Wrote {len(trace)} steps to {TRACE_PATH}")


if __name__ == "__main__":
    if "--record" in sys.argv:
        _record()
    else:
        import unittest
        unittest.main()
