import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple
import numpy as np

from config import Config
from .replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        # Simple MLP for Q-value approximation
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        # Output Q-values for all actions
        return self.net(x)


class DQNAgent:
    """
    Single DQN agent.

    Learns a policy over discrete actions using
    experience replay and a target network.
    """

    def __init__(self, state_dim: int, action_dim: int, cfg: Config, device: str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)

        # Online and target Q-networks
        self.q_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_q_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())

        # Optimizer
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=cfg.lr)

        # Experience replay buffer
        self.replay_buffer = ReplayBuffer(cfg.replay_buffer_size)

        # Discount factor
        self.gamma = cfg.gamma
        self.action_dim = action_dim

        # Epsilon-greedy exploration parameters
        self.epsilon_start = cfg.epsilon_start
        self.epsilon_end = cfg.epsilon_end
        self.epsilon_decay_steps = cfg.epsilon_decay_steps
        self.total_steps = 0

    def select_action(self, state: np.ndarray) -> int:
        """
        Select action using epsilon-greedy policy.
        """
        self.total_steps += 1

        epsilon = self._get_epsilon()
        if np.random.rand() < epsilon:
            return np.random.randint(self.action_dim)

        state_tensor = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_net(state_tensor)

        return int(q_values.argmax(dim=1).item())

    def _get_epsilon(self) -> float:
        # Linear epsilon decay
        t = min(self.total_steps, self.epsilon_decay_steps)
        frac = t / self.epsilon_decay_steps
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def store_transition(self, state, action, reward, next_state, done):
        # Push transition into replay buffer
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self) -> Tuple[float, float]:
        """
        Perform one DQN update step.
        Returns (loss, mean_q) for logging.
        """
        if len(self.replay_buffer) < self.cfg.batch_size:
            return 0.0, 0.0

        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.cfg.batch_size)

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q-values: Q(s, a)
        q_values = self.q_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # Target Q-values: r + gamma * max_a' Q_target(s', a')
        with torch.no_grad():
            next_q_values = self.target_q_net(next_states).max(dim=1)[0]
            target_q = rewards + self.gamma * (1.0 - dones) * next_q_values

        # Mean squared TD error
        loss = nn.functional.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        mean_q = q_values.mean().item()
        return loss.item(), mean_q

    def update_target_network(self):
        # Hard update of target network
        self.target_q_net.load_state_dict(self.q_net.state_dict())

    def act_greedy(self, state: np.ndarray) -> int:
        """
        Deterministic action selection (epsilon = 0).
        Used only for evaluation.
        """
        state_tensor = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_net(state_tensor)

        return int(q_values.argmax(dim=1).item())
