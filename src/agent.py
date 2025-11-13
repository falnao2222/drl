"""
AGENT.PY
---------
Implémentation d'un agent Soft Actor-Critic (SAC) pour la gestion de portefeuille.
Le code est structuré pour être réutilisable dans le mémoire d'ingénieur : il
expose les briques essentielles (buffer, réseaux, agent, boucle d'entraînement).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import GlobalConfig, get_config


def _to_tensor(array, device):
    if isinstance(array, np.ndarray):
        return torch.as_tensor(array, dtype=torch.float32, device=device)
    return torch.tensor(array, dtype=torch.float32, device=device)


class ReplayBuffer:
    """Buffer circulaire pour transitions SAC."""

    def __init__(self, state_dim, action_dim, capacity: int):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        batch = dict(
            states=self.states[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            next_states=self.next_states[idx],
            dones=self.dones[idx],
        )
        return batch

    def __len__(self):
        return self.size


def mlp(input_dim, hidden_dims, output_dim, activation=nn.ReLU, output_activation=None):
    layers = []
    dims = [input_dim] + list(hidden_dims)
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(activation())
    layers.append(nn.Linear(dims[-1], output_dim))
    if output_activation:
        layers.append(output_activation())
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """Politique Gaussienne avec tronquage de log-std."""

    def __init__(self, state_dim, action_dim, hidden_dims):
        super().__init__()
        self.net = mlp(state_dim, hidden_dims, 2 * action_dim)
        self.action_dim = action_dim
        self.log_std_min = -5
        self.log_std_max = 2

    def forward(self, state):
        mean_logstd = self.net(state)
        mean, log_std = torch.chunk(mean_logstd, 2, dim=-1)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t
        log_prob = normal.log_prob(x_t) - torch.log(1 - y_t.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, torch.tanh(mean)


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dims):
        super().__init__()
        self.net = mlp(state_dim + action_dim, hidden_dims, 1)

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=-1))


@dataclass
class SACConfig:
    gamma: float
    tau: float
    alpha: float
    lr_actor: float
    lr_critic: float
    hidden_dims: tuple
    automatic_entropy_tuning: bool
    buffer_size: int
    batch_size: int
    device: str


class SACAgent:
    """Agent SAC générique pour environnement continu."""

    def __init__(self, state_dim: int, action_dim: int, config: Optional[GlobalConfig] = None):
        self.cfg = config or get_config()
        sac_cfg = self.cfg.sac
        self.device = torch.device(self.cfg.device)

        self.actor = GaussianPolicy(state_dim, action_dim, sac_cfg.hidden_dims).to(self.device)
        self.critic1 = QNetwork(state_dim, action_dim, sac_cfg.hidden_dims).to(self.device)
        self.critic2 = QNetwork(state_dim, action_dim, sac_cfg.hidden_dims).to(self.device)
        self.target_critic1 = QNetwork(state_dim, action_dim, sac_cfg.hidden_dims).to(self.device)
        self.target_critic2 = QNetwork(state_dim, action_dim, sac_cfg.hidden_dims).to(self.device)

        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=sac_cfg.lr_actor)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=sac_cfg.lr_critic)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=sac_cfg.lr_critic)

        self.gamma = sac_cfg.gamma
        self.tau = sac_cfg.tau
        self.batch_size = sac_cfg.batch_size
        self.automatic_entropy = sac_cfg.automatic_entropy_tuning

        if self.automatic_entropy:
            self.target_entropy = -action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=sac_cfg.lr_actor)
        else:
            self.log_alpha = torch.tensor(np.log(sac_cfg.alpha))
            self.alpha_opt = None
        self.alpha = sac_cfg.alpha

        self.replay_buffer = ReplayBuffer(state_dim, action_dim, sac_cfg.buffer_size)

    # ------------------------------------------------------------------ #
    def select_action(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        state_tensor = _to_tensor(state, self.device).unsqueeze(0)
        if evaluate:
            action, _, _ = self.actor.sample(state_tensor)
        else:
            action, _, _ = self.actor.sample(state_tensor)
        return action.detach().cpu().numpy().squeeze(0)

    def update_parameters(self):
        if len(self.replay_buffer) < self.batch_size:
            return {}
        batch = self.replay_buffer.sample(self.batch_size)
        state = _to_tensor(batch["states"], self.device)
        action = _to_tensor(batch["actions"], self.device)
        reward = _to_tensor(batch["rewards"], self.device)
        next_state = _to_tensor(batch["next_states"], self.device)
        done = _to_tensor(batch["dones"], self.device)

        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_state)
            target_q1 = self.target_critic1(next_state, next_action)
            target_q2 = self.target_critic2(next_state, next_action)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_prob
            target_value = reward + (1 - done) * self.gamma * target_q

        current_q1 = self.critic1(state, action)
        current_q2 = self.critic2(state, action)
        critic1_loss = F.mse_loss(current_q1, target_value)
        critic2_loss = F.mse_loss(current_q2, target_value)

        self.critic1_opt.zero_grad()
        critic1_loss.backward()
        self.critic1_opt.step()

        self.critic2_opt.zero_grad()
        critic2_loss.backward()
        self.critic2_opt.step()

        pi, log_pi, _ = self.actor.sample(state)
        q1_pi = self.critic1(state, pi)
        q2_pi = self.critic2(state, pi)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha * log_pi - min_q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        if self.automatic_entropy:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            self.alpha = self.log_alpha.exp().item()
        else:
            alpha_loss = torch.tensor(0.0)

        self._soft_update(self.critic1, self.target_critic1)
        self._soft_update(self.critic2, self.target_critic2)

        return {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha,
        }

    def _soft_update(self, source: nn.Module, target: nn.Module):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    # ------------------------------------------------------------------ #
    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic1": self.critic1.state_dict(),
                "critic2": self.critic2.state_dict(),
                "target_critic1": self.target_critic1.state_dict(),
                "target_critic2": self.target_critic2.state_dict(),
                "log_alpha": self.log_alpha,
                "alpha": self.alpha,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic1.load_state_dict(checkpoint["critic1"])
        self.critic2.load_state_dict(checkpoint["critic2"])
        self.target_critic1.load_state_dict(checkpoint["target_critic1"])
        self.target_critic2.load_state_dict(checkpoint["target_critic2"])
        if "log_alpha" in checkpoint:
            self.log_alpha = checkpoint["log_alpha"]
            self.alpha = checkpoint["alpha"]


def train_sac(
    env,
    agent: SACAgent,
    total_steps: int,
    warmup_steps: int = 1000,
    eval_interval: int = 1000,
) -> Dict[str, float]:
    """
    Boucle d'entraînement générique SAC.
    """
    state, _ = env.reset()
    episode_reward = 0.0
    logs = {}
    for step in range(1, total_steps + 1):
        if step < warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)

        next_state, reward, done, _, info = env.step(action)
        agent.replay_buffer.push(state, action, reward, next_state, float(done))
        state = next_state
        episode_reward += reward

        update_logs = agent.update_parameters()
        if update_logs:
            logs = update_logs

        if done:
            state, _ = env.reset()
            episode_reward = 0.0

        if eval_interval and step % eval_interval == 0:
            logs["step"] = step
            logs["mean_reward"] = episode_reward / max(1, eval_interval)
    return logs
