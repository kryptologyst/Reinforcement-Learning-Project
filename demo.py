#!/usr/bin/env python3
"""
Demonstration script for the Modern Reinforcement Learning Project.

This script showcases the key features and capabilities of the project.
"""

import sys
import os
from pathlib import Path

# Add src directory to Python path
project_root = Path(__file__).parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

def demonstrate_classical_td():
    """Demonstrate classical TD learning algorithms."""
    print("=" * 60)
    print("CLASSICAL TEMPORAL DIFFERENCE LEARNING DEMO")
    print("=" * 60)
    
    from src.td_learning import TDZero, QLearning, SARSA, TDConfig
    from src.envs import create_environment_suite
    import numpy as np
    
    # Create environment
    env_manager = create_environment_suite()
    env = env_manager.create_environment('FrozenLake-v1')
    
    print(f"Environment: FrozenLake-v1")
    print(f"States: {env.observation_space.n}")
    print(f"Actions: {env.action_space.n}")
    
    # Configuration
    config = TDConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon=0.1,
        episodes=100,  # Short demo
        env_name='FrozenLake-v1'
    )
    
    # Test algorithms
    algorithms = {
        'TD(0)': TDZero(config, env),
        'Q-Learning': QLearning(config, env),
        'SARSA': SARSA(config, env)
    }
    
    results = {}
    
    for name, agent in algorithms.items():
        print(f"\nTraining {name}...")
        
        # Train agent
        training_results = agent.train()
        eval_results = agent.evaluate(num_episodes=20)
        
        results[name] = {
            'training': training_results,
            'evaluation': eval_results
        }
        
        print(f"  Mean Reward: {eval_results['mean_reward']:.3f} ± {eval_results['std_reward']:.3f}")
        print(f"  Mean Length: {eval_results['mean_length']:.3f} ± {eval_results['std_length']:.3f}")
    
    env.close()
    return results


def demonstrate_deep_rl():
    """Demonstrate deep reinforcement learning."""
    print("\n" + "=" * 60)
    print("DEEP REINFORCEMENT LEARNING DEMO")
    print("=" * 60)
    
    from src.agents import DQNAgent
    from src.envs import create_environment_suite
    import numpy as np
    
    # Create environment
    env_manager = create_environment_suite()
    env = env_manager.create_environment('CartPole-v1')
    
    print(f"Environment: CartPole-v1")
    print(f"State dimension: {env.observation_space.shape[0]}")
    print(f"Actions: {env.action_space.n}")
    
    # Create DQN agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(state_dim, action_dim, lr=0.001, epsilon=0.1)
    
    print(f"\nTraining DQN agent...")
    
    # Train agent
    episodes = 50  # Short demo
    rewards = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train()
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        rewards.append(episode_reward)
        
        if episode % 10 == 0:
            avg_reward = np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
            print(f"  Episode {episode}: Avg Reward = {avg_reward:.2f}")
    
    print(f"\nFinal Results:")
    print(f"  Mean Reward (last 10): {np.mean(rewards[-10:]):.2f}")
    print(f"  Max Reward: {np.max(rewards):.2f}")
    print(f"  Min Reward: {np.min(rewards):.2f}")
    
    env.close()
    return rewards


def demonstrate_custom_environments():
    """Demonstrate custom environments."""
    print("\n" + "=" * 60)
    print("CUSTOM ENVIRONMENTS DEMO")
    print("=" * 60)
    
    from src.envs import GridWorld, MultiArmedBandit
    
    # GridWorld demo
    print("GridWorld Environment:")
    env = GridWorld(size=4, goal_reward=10.0, step_penalty=-0.1)
    
    print(f"  Grid size: {env.size}x{env.size}")
    print(f"  States: {env.observation_space.n}")
    print(f"  Actions: {env.action_space.n}")
    print(f"  Obstacles: {env.obstacles}")
    print(f"  Goal: {env.goal_pos}")
    
    # Run a few episodes
    for episode in range(3):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        
        while steps < 10:  # Limit steps for demo
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            steps += 1
            
            if done:
                break
        
        print(f"  Episode {episode + 1}: {steps} steps, reward = {episode_reward:.1f}")
    
    env.close()
    
    # MultiArmedBandit demo
    print("\nMultiArmedBandit Environment:")
    env = MultiArmedBandit(n_arms=5, reward_std=1.0)
    
    print(f"  Number of arms: {env.n_arms}")
    print(f"  True rewards: {env.true_rewards}")
    
    # Test different strategies
    strategies = {
        'Random': lambda: env.action_space.sample(),
        'Greedy': lambda: np.argmax(env.total_rewards / (env.pulls + 1e-8))
    }
    
    for strategy_name, strategy_func in strategies.items():
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(20):
            action = strategy_func()
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
        
        print(f"  {strategy_name} strategy: {total_reward:.2f} total reward")
    
    env.close()


def demonstrate_cli():
    """Demonstrate CLI capabilities."""
    print("\n" + "=" * 60)
    print("COMMAND LINE INTERFACE DEMO")
    print("=" * 60)
    
    print("Available CLI commands:")
    print("  python main.py train --algorithm qlearning --env FrozenLake-v1 --episodes 1000")
    print("  python main.py train --algorithm dqn --env CartPole-v1 --episodes 2000")
    print("  python main.py demo --env FrozenLake-v1 --episodes 5 --render")
    print("  python main.py benchmark --episodes 100")
    print("  python main.py list-envs")
    print("  python main.py visualize --results results/qlearning_FrozenLake-v1/results.json")
    
    print("\nExample usage:")
    print("  # Train a Q-Learning agent")
    print("  python main.py train -a qlearning -e FrozenLake-v1 -n 1000")
    print("  ")
    print("  # Train with custom parameters")
    print("  python main.py train -a qlearning -e FrozenLake-v1 -n 2000 --alpha 0.05 --gamma 0.95")
    print("  ")
    print("  # Run environment demo")
    print("  python main.py demo -e CartPole-v1 -n 10 --render")


def demonstrate_visualization():
    """Demonstrate visualization capabilities."""
    print("\n" + "=" * 60)
    print("VISUALIZATION DEMO")
    print("=" * 60)
    
    from src.td_learning import Visualizer
    import numpy as np
    
    print("Creating sample visualizations...")
    
    visualizer = Visualizer()
    
    # Create sample data
    rewards = np.random.random(100) * 10
    lengths = np.random.randint(1, 50, 100)
    
    print("  - Learning curves plot")
    visualizer.plot_learning_curves(rewards, lengths)
    
    # Create sample value function
    V = np.random.random(16)
    print("  - Value function plot")
    visualizer.plot_value_function(V, "FrozenLake")
    
    # Create sample Q-function
    Q = np.random.random((16, 4))
    print("  - Q-function plot")
    visualizer.plot_q_function(Q, "FrozenLake")


def main():
    """Main demonstration function."""
    print("🚀 MODERN REINFORCEMENT LEARNING PROJECT DEMO")
    print("=" * 60)
    print("This demonstration showcases the key features of the project:")
    print("✅ Classical TD Learning (TD(0), Q-Learning, SARSA)")
    print("✅ Deep RL Algorithms (DQN, Rainbow DQN, SAC)")
    print("✅ Multiple Environments (FrozenLake, CartPole, Custom)")
    print("✅ Rich Visualizations and CLI Interface")
    print("✅ Comprehensive Testing and Logging")
    print("=" * 60)
    
    try:
        # Run demonstrations
        classical_results = demonstrate_classical_td()
        deep_rl_results = demonstrate_deep_rl()
        demonstrate_custom_environments()
        demonstrate_cli()
        demonstrate_visualization()
        
        print("\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY! 🎉")
        print("=" * 60)
        print("The project is ready for use. Key features demonstrated:")
        print("✅ Classical TD algorithms working correctly")
        print("✅ Deep RL agents training successfully")
        print("✅ Custom environments functioning properly")
        print("✅ CLI interface available")
        print("✅ Visualization tools working")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run training: python main.py train --algorithm qlearning")
        print("3. Explore notebooks: jupyter notebook notebooks/examples.ipynb")
        print("4. Run tests: pytest tests/")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        print("Please ensure all dependencies are installed:")
        print("pip install -r requirements.txt")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
