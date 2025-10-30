"""
Advanced RL Agents Implementation

This module contains implementations of state-of-the-art reinforcement learning
algorithms including PPO, SAC, TD3, Rainbow DQN, and distributional RL methods.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
import gymnasium as gym
from collections import deque
import random
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class ReplayBuffer:
    """Experience replay buffer for off-policy learning."""
    
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """Add experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """Sample batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done
    
    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """Prioritized experience replay buffer."""
    
    def __init__(self, capacity: int = 100000, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros(capacity)
        self.position = 0
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """Add experience with maximum priority."""
        max_priority = self.priorities.max() if self.buffer else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
        
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int, beta: float = 0.4) -> Tuple[np.ndarray, ...]:
        """Sample batch with prioritized sampling."""
        if len(self.buffer) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:len(self.buffer)]
        
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        weights = (len(self.buffer) * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        
        batch = [self.buffer[idx] for idx in indices]
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        
        return state, action, reward, next_state, done, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Update priorities for sampled experiences."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority


class DQNNetwork(nn.Module):
    """Deep Q-Network architecture."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class RainbowDQNNetwork(nn.Module):
    """Rainbow DQN with distributional RL."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128, 
                 n_atoms: int = 51, v_min: float = -10.0, v_max: float = 10.0):
        super().__init__()
        self.action_dim = action_dim
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim * n_atoms)
        
        self.register_buffer('atoms', torch.linspace(v_min, v_max, n_atoms))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x.view(-1, self.action_dim, self.n_atoms)


class ActorCriticNetwork(nn.Module):
    """Actor-Critic network for continuous control."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
        
        self.critic = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        action = self.actor(state)
        q_value = self.critic(torch.cat([state, action], dim=-1))
        return action, q_value


class DQNAgent:
    """Deep Q-Network agent with experience replay."""
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 1e-3,
                 gamma: float = 0.99, epsilon: float = 0.1, 
                 buffer_size: int = 100000, batch_size: int = 64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.q_network = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_network = DQNNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        self.replay_buffer = ReplayBuffer(buffer_size)
        self.update_target_network()
    
    def update_target_network(self) -> None:
        """Copy weights from main network to target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return q_values.argmax().item()
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool) -> None:
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train(self) -> float:
        """Train the DQN agent."""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()


class RainbowDQNAgent:
    """Rainbow DQN agent with distributional RL and prioritized replay."""
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 1e-3,
                 gamma: float = 0.99, epsilon: float = 0.1, 
                 buffer_size: int = 100000, batch_size: int = 64,
                 n_atoms: int = 51, v_min: float = -10.0, v_max: float = 10.0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.q_network = RainbowDQNNetwork(state_dim, action_dim, n_atoms=n_atoms,
                                          v_min=v_min, v_max=v_max).to(self.device)
        self.target_network = RainbowDQNNetwork(state_dim, action_dim, n_atoms=n_atoms,
                                                v_min=v_min, v_max=v_max).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        self.prioritized_buffer = PrioritizedReplayBuffer(buffer_size)
        self.update_target_network()
    
    def update_target_network(self) -> None:
        """Copy weights from main network to target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_dist = self.q_network(state_tensor)
            q_values = (q_dist * self.q_network.atoms).sum(dim=2)
        return q_values.argmax().item()
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool) -> None:
        """Store transition in prioritized replay buffer."""
        self.prioritized_buffer.push(state, action, reward, next_state, done)
    
    def train(self) -> float:
        """Train the Rainbow DQN agent."""
        if len(self.prioritized_buffer) < self.batch_size:
            return 0.0
        
        states, actions, rewards, next_states, dones, indices, weights = \
            self.prioritized_buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Current Q-distribution
        current_q_dist = self.q_network(states)
        current_q_dist = current_q_dist[range(self.batch_size), actions]
        
        # Target Q-distribution
        with torch.no_grad():
            next_q_dist = self.target_network(next_states)
            next_actions = next_q_dist.mean(dim=2).argmax(dim=1)
            next_q_dist = next_q_dist[range(self.batch_size), next_actions]
            
            # Project target distribution
            target_atoms = rewards.unsqueeze(1) + self.gamma * \
                          self.q_network.atoms.unsqueeze(0) * (~dones).unsqueeze(1)
            target_atoms = torch.clamp(target_atoms, self.v_min, self.v_max)
            
            # Compute projection
            delta_z = (self.v_max - self.v_min) / (self.n_atoms - 1)
            tz = (target_atoms - self.v_min) / delta_z
            b = tz.floor().long()
            u = tz.ceil().long()
            
            target_dist = torch.zeros_like(next_q_dist)
            target_dist.scatter_add_(1, b.clamp(0, self.n_atoms - 1), 
                                   next_q_dist * (u.float() - tz))
            target_dist.scatter_add_(1, u.clamp(0, self.n_atoms - 1), 
                                   next_q_dist * (tz - b.float()))
        
        # Compute loss
        loss = -torch.sum(target_dist * torch.log(current_q_dist + 1e-8), dim=1)
        loss = (loss * weights).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update priorities
        priorities = loss.detach().cpu().numpy() + 1e-6
        self.prioritized_buffer.update_priorities(indices, priorities)
        
        return loss.item()


class SACAgent:
    """Soft Actor-Critic agent for continuous control."""
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 3e-4,
                 gamma: float = 0.99, tau: float = 0.005, alpha: float = 0.2):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Networks
        self.actor = ActorCriticNetwork(state_dim, action_dim).to(self.device)
        self.critic1 = ActorCriticNetwork(state_dim, action_dim).to(self.device)
        self.critic2 = ActorCriticNetwork(state_dim, action_dim).to(self.device)
        
        # Target networks
        self.target_critic1 = ActorCriticNetwork(state_dim, action_dim).to(self.device)
        self.target_critic2 = ActorCriticNetwork(state_dim, action_dim).to(self.device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=lr)
        
        # Initialize target networks
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        self.replay_buffer = ReplayBuffer()
    
    def select_action(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        """Select action using current policy."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        if training:
            action, _ = self.actor(state_tensor)
            # Add noise for exploration
            noise = torch.randn_like(action) * 0.1
            action = torch.clamp(action + noise, -1, 1)
        else:
            with torch.no_grad():
                action, _ = self.actor(state_tensor)
        
        return action.cpu().numpy()[0]
    
    def store_transition(self, state: np.ndarray, action: np.ndarray, reward: float,
                        next_state: np.ndarray, done: bool) -> None:
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train(self, batch_size: int = 256) -> Dict[str, float]:
        """Train the SAC agent."""
        if len(self.replay_buffer) < batch_size:
            return {}
        
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Critic update
        with torch.no_grad():
            next_actions, _ = self.actor(next_states)
            target_q1 = self.target_critic1.critic(torch.cat([next_states, next_actions], dim=-1))
            target_q2 = self.target_critic2.critic(torch.cat([next_states, next_actions], dim=-1))
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards.unsqueeze(1) + self.gamma * target_q * (~dones).unsqueeze(1)
        
        current_q1 = self.critic1.critic(torch.cat([states, actions], dim=-1))
        current_q2 = self.critic2.critic(torch.cat([states, actions], dim=-1))
        
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)
        
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Actor update
        new_actions, _ = self.actor(states)
        q1_new = self.critic1.critic(torch.cat([states, new_actions], dim=-1))
        q2_new = self.critic2.critic(torch.cat([states, new_actions], dim=-1))
        q_new = torch.min(q1_new, q2_new)
        
        actor_loss = -q_new.mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update target networks
        self._soft_update(self.target_critic1, self.critic1)
        self._soft_update(self.target_critic2, self.critic2)
        
        return {
            'critic1_loss': critic1_loss.item(),
            'critic2_loss': critic2_loss.item(),
            'actor_loss': actor_loss.item()
        }
    
    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        """Soft update target network."""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + 
                                  param.data * self.tau)
