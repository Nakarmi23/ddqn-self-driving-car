"""Thresholded lexicographic DDQN, the learner of reward design D6 (issue
#34; Li & Czarnecki, AAMAS 2019).

Two objectives in priority order, each with its own Q-head on a shared
trunk: safety, thresholded at τ, then progress. An action is admissible
when it maximises min(τ, Q_safe); among the admissible actions the agent
takes the one with the highest Q_prog. So while several actions are "safe
enough" (Q_safe ≥ τ) progress decides, and when none is, the safest wins.

Targets are Li & Czarnecki's Eq. (4) with a double-DQN split, per head:
the online net picks the next action within that head's admissible set at
s′ (every action for safety, the safety-admissible ones for progress), the
target net evaluates it, and the safety target is clipped at τ:

    y_safe = min(τ, r_safe + γ(1 − done)·Q_safe^target(s′, argmax_a Q_safe^online(s′, a)))
    y_prog = r_prog + γ(1 − done)·Q_prog^target(s′, argmax_{a ∈ A(s′)} Q_prog^online(s′, a))
    A(s′)  = argmax-set of min(τ, Q_safe^online(s′, ·))

The loss is the sum of the heads' PER-weighted Huber losses and a
transition's priority its summed absolute TD error. Every other learner
hyperparameter (γ, lr, batch, PER, soft target update, gradient clip,
epsilon and beta schedules, warm-up) is DDQNAgent's, inherited.
"""
import numpy as np
import torch
import torch.nn as nn

from ai.ddqn_agent import DDQNAgent
from ai.replay_buffer import PrioritizedReplayBuffer

SAFETY, PROGRESS = 0, 1  # head order, matching D6.CHANNELS


class LexicographicQNetwork(nn.Module):
    """DDQNAgent's QNetwork hidden layer as a shared trunk, with one linear
    head per objective. Output: (batch, 2, actions), heads in priority
    order (SAFETY, PROGRESS)."""

    def __init__(self, state_size, action_size, num_heads=2):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(state_size, 256), nn.ReLU())
        self.heads = nn.ModuleList(
            nn.Linear(256, action_size) for _ in range(num_heads))

    def forward(self, x):
        features = self.trunk(x)
        return torch.stack([head(features) for head in self.heads], dim=1)


def admissible_mask(q_safe, threshold):
    """Boolean mask (same shape as q_safe, actions last) of the actions
    maximising min(threshold, Q_safe)."""
    clipped = torch.clamp(q_safe, max=threshold)
    return clipped >= clipped.max(dim=-1, keepdim=True).values


def lexicographic_action(q_safe, q_prog, threshold):
    """Per row, the Q_prog argmax within the admissible set of Q_safe."""
    masked = q_prog.masked_fill(
        ~admissible_mask(q_safe, threshold), float("-inf"))
    return torch.argmax(masked, dim=-1)


def lexicographic_targets(online_next, target_next, rewards, dones, gamma,
                          threshold):
    """(y_safe, y_prog), the Eq. (4) targets with the double-DQN split.

    online_next, target_next: (batch, 2, actions) Q-values at s′ from the
    online and target nets; rewards: (batch, 2) safety and progress
    rewards; dones: (batch,) 1.0 where s′ is terminal.
    """
    online_safe, online_prog = online_next[:, SAFETY], online_next[:, PROGRESS]
    target_safe, target_prog = target_next[:, SAFETY], target_next[:, PROGRESS]
    bootstrap = (1 - dones) * gamma

    # Safety has no objective above it: its admissible set is every action.
    safe_actions = torch.argmax(online_safe, dim=1, keepdim=True)
    y_safe = torch.clamp(
        rewards[:, SAFETY]
        + bootstrap * target_safe.gather(1, safe_actions).squeeze(1),
        max=threshold)

    prog_actions = lexicographic_action(
        online_safe, online_prog, threshold).unsqueeze(1)
    y_prog = (rewards[:, PROGRESS]
              + bootstrap * target_prog.gather(1, prog_actions).squeeze(1))
    return y_safe, y_prog


class LexicographicDDQNAgent(DDQNAgent):
    """The D6 agent: DDQNAgent's surface (choose_action, store_experience,
    learn, export/import_state, predict_batch, step_count, epsilon, memory,
    device) over a two-head network and a two-channel replay buffer.

    store_experience takes the reward as a (safety, progress) pair.
    predict_batch returns (n, 2, actions) Q-values.
    """
    TRAINING_LOG_COLUMNS = DDQNAgent.TRAINING_LOG_COLUMNS + (
        "loss_safe", "loss_prog", "td_error_safe", "td_error_prog")
    NUM_HEADS = 2

    def __init__(self, state_size, action_size, threshold, **kwargs):
        self.threshold = float(threshold)
        super().__init__(state_size, action_size, **kwargs)

    def _make_memory(self):
        return PrioritizedReplayBuffer(
            self.MEMORY_CAPACITY, self.state_size, alpha=self.priority_alpha,
            reward_size=self.NUM_HEADS)

    def _make_network(self):
        return LexicographicQNetwork(
            self.state_size, self.action_size, self.NUM_HEADS)

    def _greedy_action(self, state_t):
        q = self.online_net(state_t)[0]
        return int(lexicographic_action(
            q[SAFETY], q[PROGRESS], self.threshold).item())

    def learn(self):
        if self.is_warming_up():
            return

        indices, probs = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = self.memory.batch(
            indices)

        def tensor(array, dtype=torch.float32):
            return torch.as_tensor(array, dtype=dtype, device=self.device)

        states_t, next_states_t = tensor(states), tensor(next_states)
        actions_t = tensor(actions, torch.long)
        rewards_t, dones_t = tensor(rewards), tensor(dones)

        with torch.no_grad():
            y_safe, y_prog = lexicographic_targets(
                self.online_net(next_states_t), self.target_net(next_states_t),
                rewards_t, dones_t, self.gamma, self.threshold)

        q_values = self.online_net(states_t)
        index = actions_t.unsqueeze(1)
        current_safe = q_values[:, SAFETY].gather(1, index).squeeze(1)
        current_prog = q_values[:, PROGRESS].gather(1, index).squeeze(1)

        td_safe = (y_safe - current_safe).detach().cpu().numpy()
        td_prog = (y_prog - current_prog).detach().cpu().numpy()
        td_sum = np.abs(td_safe) + np.abs(td_prog)

        total = len(self.memory)
        weights = (total * probs) ** (-self.priority_beta)
        weights /= weights.max()
        weights_t = tensor(weights)

        loss_safe = (self.huber_loss(current_safe, y_safe) * weights_t).mean()
        loss_prog = (self.huber_loss(current_prog, y_prog) * weights_t).mean()
        loss = loss_safe + loss_prog

        loss_value = loss.item()
        self.training_log.log(
            self.step_count, f"{loss_value:.4f}", f"{np.mean(td_sum):.4f}",
            f"{loss_safe.item():.4f}", f"{loss_prog.item():.4f}",
            f"{np.mean(np.abs(td_safe)):.4f}",
            f"{np.mean(np.abs(td_prog)):.4f}")

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.step_count += 1
        self.memory.update_priorities(indices, td_sum + self.epsilon_priority)

        self._update_target_network(hard_copy=False)

        self.epsilon = self.scheduled_epsilon()
        self.priority_beta = self.scheduled_beta()

        if self.step_count % self.LOG_EVERY == 0:
            print(
                f"[Step {self.step_count}] Loss: {loss_value:.4f} "
                f"(safe {loss_safe.item():.4f}, prog {loss_prog.item():.4f}), "
                f"Epsilon: {self.epsilon:.4f}, Beta: {self.priority_beta:.3f}")

    def export_state(self, include_buffer=True):
        state = super().export_state(include_buffer)
        # Unlike DDQNAgent, the optimiser is saved too, so a resume carries
        # on with Adam's moments instead of restarting them.
        state["optimizer_state_dict"] = self.optimizer.state_dict()
        return state

    def import_state(self, data):
        super().import_state(data)
        if "optimizer_state_dict" in data:
            self.optimizer.load_state_dict(data["optimizer_state_dict"])
