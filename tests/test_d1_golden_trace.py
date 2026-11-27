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

from tests.test_run_isolation import SeededGameTestCase

TRACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "data", "d1_golden_trace.json")
SEED = 0
STEPS = 20_000
STALL_LIMIT = 300


class _TraceComplete(Exception):
    pass


def record_trace(make_run):
    """(reward, done) of every stored transition of a seeded headless run
    of STEPS warm-up steps. `make_run(run_dir, seed)` builds the Game."""
    game = make_run("trace_run", SEED)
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
        trace = record_trace(self.make_run)

        self.assertEqual(len(trace), len(golden))
        for step, (actual, expected) in enumerate(zip(trace, golden)):
            # Exact: the port must not change a single bit of the reward.
            self.assertEqual(actual, expected, f"step {step}")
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
