"""
Environment Utilities and Custom Environments

This module provides utilities for working with various RL environments
and includes custom environment implementations for testing and demonstration.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import gymnasium as gym
from gymnasium import Env, spaces
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class EnvironmentConfig:
    """Configuration for environment setup."""
    name: str
    render_mode: Optional[str] = None
    max_episode_steps: int = 1000
    kwargs: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.kwargs is None:
            self.kwargs = {}


class GridWorld(Env):
    """Custom GridWorld environment for testing RL algorithms."""
    
    def __init__(self, size: int = 5, goal_reward: float = 10.0, 
                 step_penalty: float = -0.1, obstacle_penalty: float = -1.0,
                 render_mode: Optional[str] = None):
        super().__init__()
        
        self.size = size
        self.goal_reward = goal_reward
        self.step_penalty = step_penalty
        self.obstacle_penalty = obstacle_penalty
        self.render_mode = render_mode
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(4)  # Up, Down, Left, Right
        self.observation_space = spaces.Discrete(size * size)
        
        # Initialize grid
        self.grid = np.zeros((size, size), dtype=int)
        self.obstacles = set()
        self.goal_pos = (size - 1, size - 1)
        self.start_pos = (0, 0)
        
        # Add some obstacles
        for i in range(1, size - 1):
            self.obstacles.add((i, size // 2))
        
        # Current position
        self.current_pos = self.start_pos
        
        # Action mappings
        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[int, Dict]:
        """Reset the environment."""
        super().reset(seed=seed)
        self.current_pos = self.start_pos
        state = self._pos_to_state(self.current_pos)
        info = {'position': self.current_pos}
        return state, info
    
    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict]:
        """Take a step in the environment."""
        # Get next position
        dx, dy = self.actions[action]
        next_x = max(0, min(self.size - 1, self.current_pos[0] + dx))
        next_y = max(0, min(self.size - 1, self.current_pos[1] + dy))
        next_pos = (next_x, next_y)
        
        # Check for obstacles
        if next_pos in self.obstacles:
            reward = self.obstacle_penalty
            terminated = False
        else:
            self.current_pos = next_pos
            reward = self.step_penalty
            
            # Check if goal reached
            if self.current_pos == self.goal_pos:
                reward = self.goal_reward
                terminated = True
            else:
                terminated = False
        
        truncated = False
        state = self._pos_to_state(self.current_pos)
        info = {'position': self.current_pos}
        
        return state, reward, terminated, truncated, info
    
    def _pos_to_state(self, pos: Tuple[int, int]) -> int:
        """Convert position to state index."""
        return pos[0] * self.size + pos[1]
    
    def _state_to_pos(self, state: int) -> Tuple[int, int]:
        """Convert state index to position."""
        return (state // self.size, state % self.size)
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            fig, ax = plt.subplots(figsize=(8, 8))
            
            # Draw grid
            for i in range(self.size + 1):
                ax.axhline(i - 0.5, color='black', linewidth=1)
                ax.axvline(i - 0.5, color='black', linewidth=1)
            
            # Draw obstacles
            for obs in self.obstacles:
                rect = patches.Rectangle((obs[1] - 0.5, obs[0] - 0.5), 1, 1,
                                       linewidth=1, edgecolor='black', facecolor='red')
                ax.add_patch(rect)
            
            # Draw goal
            goal_rect = patches.Rectangle((self.goal_pos[1] - 0.5, self.goal_pos[0] - 0.5), 1, 1,
                                        linewidth=1, edgecolor='black', facecolor='green')
            ax.add_patch(goal_rect)
            
            # Draw agent
            agent_circle = patches.Circle((self.current_pos[1], self.current_pos[0]), 0.3,
                                        linewidth=1, edgecolor='black', facecolor='blue')
            ax.add_patch(agent_circle)
            
            ax.set_xlim(-0.5, self.size - 0.5)
            ax.set_ylim(-0.5, self.size - 0.5)
            ax.set_aspect('equal')
            ax.set_title('GridWorld Environment')
            ax.invert_yaxis()
            
            plt.show()


class MultiArmedBandit(Env):
    """Multi-Armed Bandit environment for testing exploration strategies."""
    
    def __init__(self, n_arms: int = 10, reward_std: float = 1.0, 
                 render_mode: Optional[str] = None):
        super().__init__()
        
        self.n_arms = n_arms
        self.reward_std = reward_std
        self.render_mode = render_mode
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(n_arms)
        self.observation_space = spaces.Discrete(1)  # Single state
        
        # Initialize arm rewards (unknown to agent)
        np.random.seed(42)  # For reproducibility
        self.true_rewards = np.random.normal(0, 1, n_arms)
        
        # Track statistics
        self.pulls = np.zeros(n_arms)
        self.total_rewards = np.zeros(n_arms)
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[int, Dict]:
        """Reset the environment."""
        super().reset(seed=seed)
        info = {'true_rewards': self.true_rewards.copy()}
        return 0, info
    
    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict]:
        """Pull an arm and receive reward."""
        if action < 0 or action >= self.n_arms:
            raise ValueError(f"Invalid action {action}")
        
        # Generate reward
        reward = np.random.normal(self.true_rewards[action], self.reward_std)
        
        # Update statistics
        self.pulls[action] += 1
        self.total_rewards[action] += reward
        
        # Always terminate after one step
        terminated = True
        truncated = False
        
        info = {
            'true_reward': self.true_rewards[action],
            'pulls': self.pulls.copy(),
            'total_rewards': self.total_rewards.copy(),
            'average_rewards': self.total_rewards / (self.pulls + 1e-8)
        }
        
        return 0, reward, terminated, truncated, info
    
    def render(self):
        """Render the bandit statistics."""
        if self.render_mode == "human":
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Plot true rewards
            ax1.bar(range(self.n_arms), self.true_rewards, alpha=0.7, color='blue')
            ax1.set_title('True Arm Rewards')
            ax1.set_xlabel('Arm')
            ax1.set_ylabel('Reward')
            ax1.grid(True)
            
            # Plot average rewards
            avg_rewards = self.total_rewards / (self.pulls + 1e-8)
            ax2.bar(range(self.n_arms), avg_rewards, alpha=0.7, color='red')
            ax2.set_title('Estimated Arm Rewards')
            ax2.set_xlabel('Arm')
            ax2.set_ylabel('Average Reward')
            ax2.grid(True)
            
            plt.tight_layout()
            plt.show()


class EnvironmentManager:
    """Manager class for handling multiple environments."""
    
    def __init__(self):
        self.environments = {}
        self.configs = {}
    
    def register_environment(self, name: str, env_class: type, config: EnvironmentConfig):
        """Register a new environment."""
        self.environments[name] = env_class
        self.configs[name] = config
        logger.info(f"Registered environment: {name}")
    
    def create_environment(self, name: str) -> Env:
        """Create an environment instance."""
        if name not in self.environments:
            raise ValueError(f"Environment {name} not registered")
        
        env_class = self.environments[name]
        config = self.configs[name]
        
        return env_class(**config.kwargs)
    
    def list_environments(self) -> List[str]:
        """List all registered environments."""
        return list(self.environments.keys())
    
    def get_environment_info(self, name: str) -> Dict[str, Any]:
        """Get information about an environment."""
        if name not in self.environments:
            raise ValueError(f"Environment {name} not registered")
        
        env = self.create_environment(name)
        info = {
            'name': name,
            'observation_space': env.observation_space,
            'action_space': env.action_space,
            'config': self.configs[name]
        }
        env.close()
        return info


def create_environment_suite() -> EnvironmentManager:
    """Create a suite of environments for testing."""
    manager = EnvironmentManager()
    
    # Register Gymnasium environments
    gym_envs = [
        'CartPole-v1',
        'MountainCar-v0',
        'FrozenLake-v1',
        'Taxi-v3',
        'Acrobot-v1',
        'LunarLander-v2'
    ]
    
    for env_name in gym_envs:
        config = EnvironmentConfig(
            name=env_name,
            render_mode=None,
            max_episode_steps=1000
        )
        manager.register_environment(env_name, gym.make, config)
    
    # Register custom environments
    manager.register_environment(
        'GridWorld',
        GridWorld,
        EnvironmentConfig(
            name='GridWorld',
            render_mode='human',
            kwargs={'size': 5, 'goal_reward': 10.0, 'step_penalty': -0.1}
        )
    )
    
    manager.register_environment(
        'MultiArmedBandit',
        MultiArmedBandit,
        EnvironmentConfig(
            name='MultiArmedBandit',
            render_mode='human',
            kwargs={'n_arms': 10, 'reward_std': 1.0}
        )
    )
    
    return manager


def benchmark_environment(env: Env, num_episodes: int = 100) -> Dict[str, float]:
    """Benchmark an environment with random actions."""
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        while True:
            action = env.action_space.sample()
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            episode_length += 1
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
    
    return {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards)
    }


def visualize_environment_performance(results: Dict[str, Dict[str, float]]) -> None:
    """Visualize performance across different environments."""
    env_names = list(results.keys())
    mean_rewards = [results[env]['mean_reward'] for env in env_names]
    std_rewards = [results[env]['std_reward'] for env in env_names]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot mean rewards
    ax1.bar(env_names, mean_rewards, yerr=std_rewards, capsize=5, alpha=0.7)
    ax1.set_title('Mean Episode Rewards by Environment')
    ax1.set_ylabel('Mean Reward')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Plot episode lengths
    mean_lengths = [results[env]['mean_length'] for env in env_names]
    std_lengths = [results[env]['std_length'] for env in env_names]
    
    ax2.bar(env_names, mean_lengths, yerr=std_lengths, capsize=5, alpha=0.7, color='orange')
    ax2.set_title('Mean Episode Lengths by Environment')
    ax2.set_ylabel('Mean Length')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage
    manager = create_environment_suite()
    
    print("Available environments:")
    for env_name in manager.list_environments():
        print(f"  - {env_name}")
    
    # Test GridWorld
    env = manager.create_environment('GridWorld')
    print(f"\nGridWorld info:")
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")
    
    # Run a few episodes
    for episode in range(3):
        state, _ = env.reset()
        done = False
        steps = 0
        
        while not done and steps < 50:
            action = env.action_space.sample()
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        print(f"Episode {episode + 1}: {steps} steps, reward: {reward}")
    
    env.close()
