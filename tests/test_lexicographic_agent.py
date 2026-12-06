"""The D6 thresholded lexicographic DDQN agent's public surface (issue #34),
on small tensors with hand-set Q-values."""
import csv
import os
import tempfile
import unittest
from unittest import mock

from tests import require_training_stack

require_training_stack()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ai.lexicographic_agent import (  # noqa: E402
    LexicographicDDQNAgent, admissible_mask, lexicographic_action,
    lexicographic_targets)

TAU = -0.2
STATE_SIZE, ACTIONS = 4, 5


class FixedQ(nn.Module):
    """A network that answers every state with the same hand-set Q-values,
    shaped (batch, 2, actions)."""

    def __init__(self, q_safe, q_prog):
        super().__init__()
        # A buffer, so .to(device) moves it with the agent's device (MPS,
        # CUDA) like a real network.
        self.register_buffer(
            "q", torch.tensor([q_safe, q_prog], dtype=torch.float32))
        # A parameter with no effect on the output, so a learning step
        # still has something to back-propagate into.
        self.unused = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return self.q.expand(x.shape[0], -1, -1) + 0 * self.unused


def make_agent(log_dir, threshold=TAU):
    with mock.patch("builtins.print"):
        agent = LexicographicDDQNAgent(
            STATE_SIZE, ACTIONS, threshold=threshold, log_dir=log_dir)
    agent.WARMUP_TRANSITIONS = agent.batch_size
    return agent


class AgentTestCase(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.log_dir = self._tmp.name
        self._agents = []

    def tearDown(self):
        for agent in self._agents:
            agent.training_log.close()

    def agent(self, **kwargs):
        agent = make_agent(self.log_dir, **kwargs)
        self._agents.append(agent)
        return agent

    def fill(self, agent, n, seed=0):
        rng = np.random.default_rng(seed)
        for i in range(n):
            agent.store_experience(
                rng.normal(size=STATE_SIZE), int(rng.integers(ACTIONS)),
                (-1.0 if i % 7 == 0 else 0.0, float(rng.normal())),
                rng.normal(size=STATE_SIZE), i % 7 == 0)


class ActionSelectionTest(AgentTestCase):

    def test_admissible_set_is_the_argmax_set_of_q_safe_clipped_at_tau(self):
        # Actions 0, 1 and 3 clear τ (clipped to τ, tied); 2 and 4 don't.
        q_safe = torch.tensor([[-0.1, -0.2, -0.5, 0.0, -0.21]])
        self.assertEqual(admissible_mask(q_safe, TAU).tolist(),
                         [[True, True, False, True, False]])

    def test_when_no_action_clears_tau_only_the_safest_are_admissible(self):
        q_safe = torch.tensor([[-0.9, -0.5, -0.5, -0.7, -0.6]])
        self.assertEqual(admissible_mask(q_safe, TAU).tolist(),
                         [[False, True, True, False, False]])

    def test_greedy_action_is_the_progress_argmax_within_the_admissible_set(self):
        agent = self.agent()
        # Progress prefers action 2 overall, but 2 isn't safe enough; of the
        # admissible 0, 1, 3, action 3 has the most progress.
        agent.online_net = FixedQ([-0.1, -0.2, -0.5, 0.0, -0.21],
                                  [1.0, 2.0, 9.0, 3.0, 8.0])
        self.assertEqual(agent.choose_action(np.zeros(STATE_SIZE),
                                             greedy=True), 3)

        agent.online_net = FixedQ([-0.9, -0.5, -0.5, -0.7, -0.6],
                                  [9.0, 1.0, 2.0, 9.0, 9.0])
        self.assertEqual(agent.choose_action(np.zeros(STATE_SIZE),
                                             greedy=True), 2)

    def test_epsilon_greedy_as_ddqn_agent(self):
        agent = self.agent()
        agent.online_net = FixedQ([0.0] * ACTIONS, [0, 0, 0, 0, 1.0])
        self.fill(agent, agent.WARMUP_TRANSITIONS)
        agent.epsilon = 0.0
        self.assertEqual(agent.choose_action(np.zeros(STATE_SIZE)), 4)
        agent.epsilon = 1.0
        actions = {agent.choose_action(np.zeros(STATE_SIZE))
                   for _ in range(200)}
        self.assertEqual(actions, set(range(ACTIONS)))

    def test_lexicographic_action_per_row(self):
        q_safe = torch.tensor([[0.0, 0.0, -1.0], [-1.0, -0.3, -0.4]])
        q_prog = torch.tensor([[1.0, 2.0, 5.0], [5.0, 0.0, 1.0]])
        self.assertEqual(lexicographic_action(q_safe, q_prog, TAU).tolist(),
                         [1, 1])


class TargetTest(unittest.TestCase):

    def test_targets_match_eq_4_with_the_double_dqn_split(self):
        gamma = 0.9
        # Two next states, three actions; [:, 0] safety, [:, 1] progress.
        online_next = torch.tensor([
            # s′₀: online safety argmax is action 2; admissible {0, 2}
            # (both ≥ τ), progress argmax within it is action 0 (action 1
            # has more progress but isn't admissible).
            [[-0.1, -0.5, 0.3], [4.0, 7.0, 1.0]],
            # s′₁: nothing clears τ; safest is action 1 alone.
            [[-0.6, -0.3, -0.9], [9.0, 2.0, 8.0]],
        ])
        target_next = torch.tensor([
            [[-0.05, -0.4, 0.5], [10.0, 20.0, 30.0]],
            [[-0.7, -0.35, -0.8], [11.0, 12.0, 13.0]],
        ])
        rewards = torch.tensor([[0.0, 1.5], [0.0, -0.5]])
        dones = torch.tensor([0.0, 0.0])

        y_safe, y_prog = lexicographic_targets(
            online_next, target_next, rewards, dones, gamma, TAU)

        # Safety: target net at the online argmax over all actions, then
        # min(τ, ·): s′₀ → min(-0.2, 0.9·0.5) = -0.2; s′₁ → 0.9·-0.35.
        self.assertTrue(torch.allclose(
            y_safe, torch.tensor([TAU, 0.9 * -0.35])))
        # Progress: target net at the online progress argmax within the
        # admissible set: s′₀ → action 0, s′₁ → action 1.
        self.assertTrue(torch.allclose(
            y_prog, torch.tensor([1.5 + 0.9 * 10.0, -0.5 + 0.9 * 12.0])))

    def test_terminal_transitions_do_not_bootstrap(self):
        q = torch.tensor([[[0.0, 0.0], [5.0, 6.0]]])
        y_safe, y_prog = lexicographic_targets(
            q, q, torch.tensor([[-1.0, -12.0]]), torch.tensor([1.0]),
            0.99, TAU)
        self.assertEqual(y_safe.tolist(), [-1.0])
        self.assertEqual(y_prog.tolist(), [-12.0])


class LearningTest(AgentTestCase):

    def test_learn_logs_per_head_losses_each_step(self):
        agent = self.agent()
        self.fill(agent, agent.batch_size)
        for _ in range(3):
            agent.learn()
        agent.training_log.flush()

        with open(os.path.join(self.log_dir, "training_metrics.csv"),
                  newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            list(rows[0]),
            ["step", "loss", "avg_td_error", "loss_safe", "loss_prog",
             "td_error_safe", "td_error_prog"])
        self.assertEqual([int(r["step"]) for r in rows], [0, 1, 2])
        for row in rows:
            self.assertAlmostEqual(
                float(row["loss"]),
                float(row["loss_safe"]) + float(row["loss_prog"]), delta=2e-4)
            self.assertAlmostEqual(
                float(row["avg_td_error"]),
                float(row["td_error_safe"]) + float(row["td_error_prog"]),
                delta=2e-4)
        self.assertEqual(agent.step_count, 3)

    def test_priorities_are_the_summed_absolute_td_errors(self):
        agent = self.agent()
        self.fill(agent, agent.batch_size)
        online = FixedQ([0.0, -0.5, -0.1, -0.3, -1.0],
                        [1, 2, 3, 4, 5]).to(agent.device)
        agent.online_net = online
        agent.target_net = online
        agent.optimizer = torch.optim.Adam(online.parameters())
        updates = []
        original = agent.memory.update_priorities
        with mock.patch.object(
                agent.memory, "update_priorities",
                side_effect=lambda i, p: (updates.append((i, p)),
                                          original(i, p))):
            agent.learn()

        (indices, priorities), = updates
        _, actions, rewards, _, dones = agent.memory.batch(indices)
        q_safe = np.array([0.0, -0.5, -0.1, -0.3, -1.0])
        q_prog = np.array([1, 2, 3, 4, 5], dtype=float)
        y_safe = np.minimum(TAU, rewards[:, 0] + (1 - dones) * agent.gamma * 0.0)
        # Admissible: actions 0 and 2 (≥ τ); progress argmax within: 2.
        y_prog = rewards[:, 1] + (1 - dones) * agent.gamma * 3.0
        expected = (np.abs(y_safe - q_safe[actions])
                    + np.abs(y_prog - q_prog[actions]))
        np.testing.assert_allclose(
            priorities, expected + agent.epsilon_priority, rtol=1e-5)


class SaveResumeTest(AgentTestCase):

    def test_export_import_round_trips_heads_optimiser_and_buffer(self):
        agent = self.agent()
        self.fill(agent, agent.batch_size + 20)
        for _ in range(4):
            agent.learn()
        path = os.path.join(self.log_dir, "checkpoint.pt")
        torch.save(agent.export_state(), path)

        resumed = self.agent()
        resumed.import_state(torch.load(path, weights_only=False))

        for net in ("online_net", "target_net"):
            saved = getattr(agent, net).state_dict()
            loaded = getattr(resumed, net).state_dict()
            self.assertEqual(set(saved), set(loaded))
            self.assertTrue(any(k.startswith("heads.1") for k in loaded))
            for key in saved:
                self.assertTrue(torch.equal(saved[key], loaded[key]), key)

        saved_opt = agent.optimizer.state_dict()
        loaded_opt = resumed.optimizer.state_dict()
        self.assertEqual(loaded_opt["param_groups"], saved_opt["param_groups"])
        self.assertTrue(saved_opt["state"])
        for index, values in saved_opt["state"].items():
            for name, value in values.items():
                self.assertTrue(torch.equal(
                    torch.as_tensor(value),
                    torch.as_tensor(loaded_opt["state"][index][name])), name)

        self.assertEqual(resumed.step_count, 4)
        self.assertEqual(resumed.epsilon, agent.epsilon)
        self.assertEqual(len(resumed.memory), len(agent.memory))
        self.assertEqual(resumed.memory.rewards.shape[1:], (2,))
        for name in ("states", "actions", "rewards", "next_states", "dones",
                     "priorities"):
            np.testing.assert_array_equal(
                agent.memory.export_state()[name],
                resumed.memory.export_state()[name], err_msg=name)

        # The resumed agent learns the same next step.
        state = np.random.get_state()
        agent.learn()
        np.random.set_state(state)
        resumed.learn()
        for key, value in agent.online_net.state_dict().items():
            self.assertTrue(torch.equal(
                value, resumed.online_net.state_dict()[key]), key)

    def test_history_export_without_buffer_keeps_the_optimiser(self):
        agent = self.agent()
        state = agent.export_state(include_buffer=False)
        self.assertNotIn("replay_buffer", state)
        self.assertIn("optimizer_state_dict", state)

    def test_predict_batch_gives_both_heads(self):
        agent = self.agent()
        q = agent.predict_batch(agent.online_net, np.zeros((3, STATE_SIZE)))
        self.assertEqual(q.shape, (3, 2, ACTIONS))


if __name__ == "__main__":
    unittest.main()
