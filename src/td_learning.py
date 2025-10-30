"""
Modern Temporal Difference Learning Implementation

This module provides a comprehensive implementation of temporal difference learning
algorithms including TD(0), Q-Learning, SARSA, and modern deep RL methods.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import gymnasium as gym
from gymnasium import Env
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging
from pathlib import Path
import json
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TDConfig:
    """Configuration class for TD learning parameters."""
    alpha: float = 0.1  # Learning rate
    gamma: float = 0.99  # Discount factor
    epsilon: float = 0.1  # Exploration rate
    episodes: int = 1000
    max_steps: int = 1000
    env_name: str = "FrozenLake-v1"
    is_slippery: bool = False
    render_mode: Optional[str] = None


class TDLearner(ABC):
    """Abstract base class for temporal difference learning algorithms."""
    
    def __init__(self, config: TDConfig, env: Env):
        self.config = config
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.V = np.zeros(self.n_states)  # State values
        self.Q = np.zeros((self.n_states, self.n_actions))  # Action values
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        
    @abstractmethod
    def update(self, state: int, action: int, reward: float, 
               next_state: int, done: bool) -> None:
        """Update the value function based on the TD error."""
        pass
    
    def epsilon_greedy_policy(self, state: int) -> int:
        """Epsilon-greedy policy for action selection."""
        if np.random.random() < self.config.epsilon:
            return self.env.action_space.sample()
        return np.argmax(self.Q[state])
    
    def greedy_policy(self, state: int) -> int:
        """Greedy policy for action selection."""
        return np.argmax(self.Q[state])
    
    def train(self) -> Dict[str, List[float]]:
        """Train the agent using the TD learning algorithm."""
        logger.info(f"Starting training for {self.config.episodes} episodes")
        
        for episode in range(self.config.episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(self.config.max_steps):
                action = self.epsilon_greedy_policy(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                # Update value function
                self.update(state, action, reward, next_state, done)
                
                episode_reward += reward
                episode_length += 1
                state = next_state
                
                if done:
                    break
            
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            
            if episode % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                logger.info(f"Episode {episode}, Average Reward: {avg_reward:.3f}")
        
        return {
            'rewards': self.episode_rewards,
            'lengths': self.episode_lengths
        }
    
    def evaluate(self, num_episodes: int = 100) -> Dict[str, float]:
        """Evaluate the trained agent."""
        logger.info(f"Evaluating agent for {num_episodes} episodes")
        
        eval_rewards = []
        eval_lengths = []
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(self.config.max_steps):
                action = self.greedy_policy(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                state = next_state
                
                if done:
                    break
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
        
        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_length': np.mean(eval_lengths),
            'std_length': np.std(eval_lengths)
        }


class TDZero(TDLearner):
    """TD(0) algorithm implementation."""
    
    def update(self, state: int, action: int, reward: float, 
               next_state: int, done: bool) -> None:
        """TD(0) update rule."""
        if done:
            target = reward
        else:
            target = reward + self.config.gamma * self.V[next_state]
        
        td_error = target - self.V[state]
        self.V[state] += self.config.alpha * td_error


class QLearning(TDLearner):
    """Q-Learning algorithm implementation."""
    
    def update(self, state: int, action: int, reward: float, 
               next_state: int, done: bool) -> None:
        """Q-Learning update rule."""
        if done:
            target = reward
        else:
            target = reward + self.config.gamma * np.max(self.Q[next_state])
        
        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.config.alpha * td_error


class SARSA(TDLearner):
    """SARSA algorithm implementation."""
    
    def update(self, state: int, action: int, reward: float, 
               next_state: int, done: bool) -> None:
        """SARSA update rule."""
        next_action = self.epsilon_greedy_policy(next_state)
        
        if done:
            target = reward
        else:
            target = reward + self.config.gamma * self.Q[next_state, next_action]
        
        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.config.alpha * td_error


class ModernRLTrainer:
    """Trainer class for modern RL algorithms using stable-baselines3."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def train_with_sb3(self, algorithm: str = "PPO") -> None:
        """Train using stable-baselines3 algorithms."""
        try:
            from stable_baselines3 import PPO, SAC, TD3, A2C, DQN
            from stable_baselines3.common.env_util import make_vec_env
            from stable_baselines3.common.callbacks import EvalCallback
            
            # Create vectorized environment
            env = make_vec_env(self.config['env_name'], n_envs=4)
            eval_env = make_vec_env(self.config['env_name'], n_envs=1)
            
            # Initialize algorithm
            if algorithm == "PPO":
                model = PPO("MlpPolicy", env, verbose=1, **self.config.get('hyperparams', {}))
            elif algorithm == "SAC":
                model = SAC("MlpPolicy", env, verbose=1, **self.config.get('hyperparams', {}))
            elif algorithm == "TD3":
                model = TD3("MlpPolicy", env, verbose=1, **self.config.get('hyperparams', {}))
            elif algorithm == "A2C":
                model = A2C("MlpPolicy", env, verbose=1, **self.config.get('hyperparams', {}))
            elif algorithm == "DQN":
                model = DQN("MlpPolicy", env, verbose=1, **self.config.get('hyperparams', {}))
            else:
                raise ValueError(f"Unsupported algorithm: {algorithm}")
            
            # Setup evaluation callback
            eval_callback = EvalCallback(
                eval_env, 
                best_model_save_path='./logs/',
                log_path='./logs/', 
                eval_freq=10000
            )
            
            # Train the model
            model.learn(total_timesteps=self.config.get('total_timesteps', 100000), 
                       callback=eval_callback)
            
            # Save the model
            model.save(f"./models/{algorithm.lower()}_model")
            logger.info(f"Training completed. Model saved as {algorithm.lower()}_model")
            
        except ImportError:
            logger.warning("stable-baselines3 not available. Install with: pip install stable-baselines3")


class Visualizer:
    """Class for visualizing training results and policies."""
    
    @staticmethod
    def plot_learning_curves(rewards: List[float], lengths: List[int], 
                           window: int = 100) -> None:
        """Plot learning curves for rewards and episode lengths."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot rewards
        ax1.plot(rewards, alpha=0.3, color='blue')
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax1.plot(range(window-1, len(rewards)), moving_avg, color='red', linewidth=2)
        ax1.set_title('Episode Rewards')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.grid(True)
        
        # Plot episode lengths
        ax2.plot(lengths, alpha=0.3, color='green')
        if len(lengths) >= window:
            moving_avg = np.convolve(lengths, np.ones(window)/window, mode='valid')
            ax2.plot(range(window-1, len(lengths)), moving_avg, color='red', linewidth=2)
        ax2.set_title('Episode Lengths')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Length')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_value_function(V: np.ndarray, env_name: str = "FrozenLake") -> None:
        """Plot the learned value function."""
        if env_name == "FrozenLake-v1":
            # Reshape for 4x4 grid
            V_grid = V.reshape((4, 4))
            plt.figure(figsize=(8, 6))
            sns.heatmap(V_grid, annot=True, fmt='.3f', cmap='coolwarm', 
                       cbar_kws={'label': 'State Value'})
            plt.title('Learned State Value Function')
            plt.xlabel('Column')
            plt.ylabel('Row')
            plt.show()
        else:
            plt.figure(figsize=(10, 6))
            plt.plot(V)
            plt.title('Learned State Values')
            plt.xlabel('State')
            plt.ylabel('Value')
            plt.grid(True)
            plt.show()
    
    @staticmethod
    def plot_q_function(Q: np.ndarray, env_name: str = "FrozenLake") -> None:
        """Plot the learned Q-function."""
        if env_name == "FrozenLake-v1":
            # Reshape for 4x4 grid
            Q_grid = Q.reshape((4, 4, -1))
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            action_names = ['Left', 'Down', 'Right', 'Up']
            
            for i, ax in enumerate(axes.flat):
                if i < Q_grid.shape[2]:
                    sns.heatmap(Q_grid[:, :, i], annot=True, fmt='.3f', 
                               cmap='coolwarm', ax=ax, cbar_kws={'label': 'Q-Value'})
                    ax.set_title(f'Q-values for Action: {action_names[i]}')
                    ax.set_xlabel('Column')
                    ax.set_ylabel('Row')
            
            plt.tight_layout()
            plt.show()
        else:
            plt.figure(figsize=(12, 8))
            for action in range(Q.shape[1]):
                plt.plot(Q[:, action], label=f'Action {action}')
            plt.title('Learned Q-function')
            plt.xlabel('State')
            plt.ylabel('Q-value')
            plt.legend()
            plt.grid(True)
            plt.show()


def main():
    """Main function to demonstrate TD learning algorithms."""
    # Configuration
    config = TDConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon=0.1,
        episodes=1000,
        env_name="FrozenLake-v1",
        is_slippery=False
    )
    
    # Create environment
    env = gym.make(config.env_name, is_slippery=config.is_slippery)
    
    # Test different algorithms
    algorithms = {
        'TD(0)': TDZero(config, env),
        'Q-Learning': QLearning(config, env),
        'SARSA': SARSA(config, env)
    }
    
    results = {}
    
    for name, agent in algorithms.items():
        logger.info(f"Training {name}...")
        training_results = agent.train()
        eval_results = agent.evaluate()
        
        results[name] = {
            'training': training_results,
            'evaluation': eval_results,
            'agent': agent
        }
        
        logger.info(f"{name} - Mean Reward: {eval_results['mean_reward']:.3f} ± {eval_results['std_reward']:.3f}")
    
    # Visualize results
    visualizer = Visualizer()
    
    for name, result in results.items():
        logger.info(f"Plotting results for {name}...")
        visualizer.plot_learning_curves(
            result['training']['rewards'], 
            result['training']['lengths']
        )
        
        if hasattr(result['agent'], 'V'):
            visualizer.plot_value_function(result['agent'].V, config.env_name)
        
        if hasattr(result['agent'], 'Q'):
            visualizer.plot_q_function(result['agent'].Q, config.env_name)


if __name__ == "__main__":
    main()
