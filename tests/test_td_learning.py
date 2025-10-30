"""
Unit tests for the reinforcement learning project.

This module contains comprehensive tests for all major components including
TD learning algorithms, deep RL agents, environments, and utilities.
"""

import pytest
import numpy as np
import gymnasium as gym
from unittest.mock import Mock, patch
import tempfile
import os

# Import our modules
from src.td_learning import TDZero, QLearning, SARSA, TDConfig, Visualizer, ModernRLTrainer
from src.agents import DQNAgent, RainbowDQNAgent, SACAgent, ReplayBuffer, PrioritizedReplayBuffer
from src.envs import GridWorld, MultiArmedBandit, EnvironmentManager, EnvironmentConfig


class TestTDConfig:
    """Test TDConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = TDConfig()
        assert config.alpha == 0.1
        assert config.gamma == 0.99
        assert config.epsilon == 0.1
        assert config.episodes == 1000
        assert config.env_name == "FrozenLake-v1"
        assert config.is_slippery == False
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = TDConfig(
            alpha=0.05,
            gamma=0.95,
            epsilon=0.2,
            episodes=500,
            env_name="CartPole-v1"
        )
        assert config.alpha == 0.05
        assert config.gamma == 0.95
        assert config.epsilon == 0.2
        assert config.episodes == 500
        assert config.env_name == "CartPole-v1"


class TestTDAlgorithms:
    """Test classical TD learning algorithms."""
    
    @pytest.fixture
    def env(self):
        """Create a test environment."""
        return gym.make("FrozenLake-v1", is_slippery=False)
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return TDConfig(episodes=10, alpha=0.1, gamma=0.99, epsilon=0.1)
    
    def test_td_zero_initialization(self, env, config):
        """Test TD(0) agent initialization."""
        agent = TDZero(config, env)
        assert agent.n_states == 16
        assert agent.n_actions == 4
        assert len(agent.V) == 16
        assert np.all(agent.V == 0)
    
    def test_q_learning_initialization(self, env, config):
        """Test Q-Learning agent initialization."""
        agent = QLearning(config, env)
        assert agent.n_states == 16
        assert agent.n_actions == 4
        assert agent.Q.shape == (16, 4)
        assert np.all(agent.Q == 0)
    
    def test_sarsa_initialization(self, env, config):
        """Test SARSA agent initialization."""
        agent = SARSA(config, env)
        assert agent.n_states == 16
        assert agent.n_actions == 4
        assert agent.Q.shape == (16, 4)
        assert np.all(agent.Q == 0)
    
    def test_epsilon_greedy_policy(self, env, config):
        """Test epsilon-greedy policy."""
        agent = QLearning(config, env)
        
        # Test greedy action selection
        agent.Q[0, 2] = 1.0  # Set action 2 as best for state 0
        agent.config.epsilon = 0.0  # No exploration
        
        action = agent.epsilon_greedy_policy(0)
        assert action == 2
    
    def test_td_zero_update(self, env, config):
        """Test TD(0) update rule."""
        agent = TDZero(config, env)
        
        # Initial state value
        initial_value = agent.V[0]
        
        # TD(0) update
        agent.update(state=0, action=0, reward=1.0, next_state=1, done=False)
        
        # Check that value was updated
        assert agent.V[0] != initial_value
    
    def test_q_learning_update(self, env, config):
        """Test Q-Learning update rule."""
        agent = QLearning(config, env)
        
        # Initial Q-value
        initial_q = agent.Q[0, 0]
        
        # Q-Learning update
        agent.update(state=0, action=0, reward=1.0, next_state=1, done=False)
        
        # Check that Q-value was updated
        assert agent.Q[0, 0] != initial_q
    
    def test_sarsa_update(self, env, config):
        """Test SARSA update rule."""
        agent = SARSA(config, env)
        
        # Initial Q-value
        initial_q = agent.Q[0, 0]
        
        # SARSA update
        agent.update(state=0, action=0, reward=1.0, next_state=1, done=False)
        
        # Check that Q-value was updated
        assert agent.Q[0, 0] != initial_q


class TestReplayBuffer:
    """Test experience replay buffer."""
    
    def test_replay_buffer_initialization(self):
        """Test replay buffer initialization."""
        buffer = ReplayBuffer(capacity=1000)
        assert len(buffer) == 0
        assert buffer.buffer.maxlen == 1000
    
    def test_replay_buffer_push(self):
        """Test adding experiences to buffer."""
        buffer = ReplayBuffer(capacity=10)
        
        # Add experiences
        for i in range(5):
            buffer.push(
                state=np.array([i]),
                action=i,
                reward=float(i),
                next_state=np.array([i + 1]),
                done=False
            )
        
        assert len(buffer) == 5
    
    def test_replay_buffer_sample(self):
        """Test sampling from buffer."""
        buffer = ReplayBuffer(capacity=100)
        
        # Add experiences
        for i in range(50):
            buffer.push(
                state=np.array([i]),
                action=i % 4,
                reward=float(i),
                next_state=np.array([i + 1]),
                done=i % 10 == 0
            )
        
        # Sample batch
        batch = buffer.sample(batch_size=10)
        states, actions, rewards, next_states, dones = batch
        
        assert len(states) == 10
        assert len(actions) == 10
        assert len(rewards) == 10
        assert len(next_states) == 10
        assert len(dones) == 10
    
    def test_prioritized_replay_buffer(self):
        """Test prioritized replay buffer."""
        buffer = PrioritizedReplayBuffer(capacity=100, alpha=0.6)
        
        # Add experiences
        for i in range(20):
            buffer.push(
                state=np.array([i]),
                action=i % 4,
                reward=float(i),
                next_state=np.array([i + 1]),
                done=False
            )
        
        # Sample with priorities
        batch = buffer.sample(batch_size=5, beta=0.4)
        states, actions, rewards, next_states, dones, indices, weights = batch
        
        assert len(states) == 5
        assert len(indices) == 5
        assert len(weights) == 5


class TestDQNAgent:
    """Test Deep Q-Network agent."""
    
    def test_dqn_initialization(self):
        """Test DQN agent initialization."""
        agent = DQNAgent(state_dim=4, action_dim=2)
        assert agent.state_dim == 4
        assert agent.action_dim == 2
        assert agent.gamma == 0.99
        assert agent.epsilon == 0.1
    
    def test_dqn_action_selection(self):
        """Test DQN action selection."""
        agent = DQNAgent(state_dim=4, action_dim=2)
        
        # Test random action selection
        state = np.array([1, 2, 3, 4])
        action = agent.select_action(state, training=True)
        assert action in [0, 1]
        
        # Test greedy action selection
        agent.epsilon = 0.0
        action = agent.select_action(state, training=False)
        assert action in [0, 1]
    
    def test_dqn_store_transition(self):
        """Test storing transitions."""
        agent = DQNAgent(state_dim=4, action_dim=2)
        
        # Store transition
        agent.store_transition(
            state=np.array([1, 2, 3, 4]),
            action=1,
            reward=1.0,
            next_state=np.array([2, 3, 4, 5]),
            done=False
        )
        
        assert len(agent.replay_buffer) == 1
    
    def test_dqn_train(self):
        """Test DQN training."""
        agent = DQNAgent(state_dim=4, action_dim=2, batch_size=32)
        
        # Add enough experiences for training
        for i in range(50):
            agent.store_transition(
                state=np.array([i % 4]),
                action=i % 2,
                reward=float(i),
                next_state=np.array([(i + 1) % 4]),
                done=i % 10 == 0
            )
        
        # Train
        loss = agent.train()
        assert isinstance(loss, float)


class TestCustomEnvironments:
    """Test custom environment implementations."""
    
    def test_grid_world_initialization(self):
        """Test GridWorld environment initialization."""
        env = GridWorld(size=5)
        assert env.size == 5
        assert env.observation_space.n == 25
        assert env.action_space.n == 4
        assert env.current_pos == (0, 0)
    
    def test_grid_world_reset(self):
        """Test GridWorld reset."""
        env = GridWorld(size=5)
        state, info = env.reset()
        assert state == 0
        assert info['position'] == (0, 0)
        assert env.current_pos == (0, 0)
    
    def test_grid_world_step(self):
        """Test GridWorld step."""
        env = GridWorld(size=5)
        state, info = env.reset()
        
        # Take a step
        next_state, reward, terminated, truncated, info = env.step(0)  # Up action
        
        assert isinstance(next_state, int)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert 'position' in info
    
    def test_multi_armed_bandit_initialization(self):
        """Test MultiArmedBandit initialization."""
        env = MultiArmedBandit(n_arms=10)
        assert env.n_arms == 10
        assert env.action_space.n == 10
        assert env.observation_space.n == 1
        assert len(env.true_rewards) == 10
    
    def test_multi_armed_bandit_step(self):
        """Test MultiArmedBandit step."""
        env = MultiArmedBandit(n_arms=5)
        state, info = env.reset()
        
        # Pull an arm
        next_state, reward, terminated, truncated, info = env.step(2)
        
        assert next_state == 0
        assert isinstance(reward, float)
        assert terminated == True
        assert truncated == False
        assert 'true_reward' in info
        assert 'pulls' in info


class TestEnvironmentManager:
    """Test environment manager."""
    
    def test_environment_manager_initialization(self):
        """Test environment manager initialization."""
        manager = EnvironmentManager()
        assert isinstance(manager.environments, dict)
        assert isinstance(manager.configs, dict)
    
    def test_register_environment(self):
        """Test environment registration."""
        manager = EnvironmentManager()
        config = EnvironmentConfig(name="TestEnv")
        
        manager.register_environment("TestEnv", GridWorld, config)
        assert "TestEnv" in manager.environments
        assert "TestEnv" in manager.configs
    
    def test_list_environments(self):
        """Test listing environments."""
        manager = EnvironmentManager()
        config = EnvironmentConfig(name="TestEnv")
        
        manager.register_environment("TestEnv", GridWorld, config)
        environments = manager.list_environments()
        
        assert "TestEnv" in environments


class TestVisualizer:
    """Test visualization utilities."""
    
    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        visualizer = Visualizer()
        assert visualizer is not None
    
    def test_plot_learning_curves(self):
        """Test learning curve plotting."""
        visualizer = Visualizer()
        
        # Create dummy data
        rewards = np.random.random(100)
        lengths = np.random.randint(1, 50, 100)
        
        # This should not raise an exception
        try:
            visualizer.plot_learning_curves(rewards, lengths)
        except Exception as e:
            pytest.fail(f"plot_learning_curves raised {e}")
    
    def test_plot_value_function(self):
        """Test value function plotting."""
        visualizer = Visualizer()
        
        # Create dummy value function
        V = np.random.random(16)
        
        # This should not raise an exception
        try:
            visualizer.plot_value_function(V, "FrozenLake")
        except Exception as e:
            pytest.fail(f"plot_value_function raised {e}")


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_training(self):
        """Test end-to-end training process."""
        env = gym.make("FrozenLake-v1", is_slippery=False)
        config = TDConfig(episodes=5, alpha=0.1, gamma=0.99, epsilon=0.1)
        
        agent = QLearning(config, env)
        
        # Train for a few episodes
        for episode in range(5):
            state, _ = env.reset()
            done = False
            
            while not done:
                action = agent.epsilon_greedy_policy(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                agent.update(state, action, reward, next_state, done)
                state = next_state
        
        # Check that agent learned something
        assert len(agent.episode_rewards) == 5
        assert len(agent.episode_lengths) == 5
        
        env.close()
    
    def test_configuration_loading(self):
        """Test configuration file loading."""
        # Create a temporary config file
        config_data = """
default:
  env_name: "FrozenLake-v1"
  episodes: 100
  alpha: 0.1
  gamma: 0.99
  epsilon: 0.1
"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(config_data)
            config_path = f.name
        
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            assert config['default']['env_name'] == "FrozenLake-v1"
            assert config['default']['episodes'] == 100
            assert config['default']['alpha'] == 0.1
            
        finally:
            os.unlink(config_path)


if __name__ == "__main__":
    pytest.main([__file__])
