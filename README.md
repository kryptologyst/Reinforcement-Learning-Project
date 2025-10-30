# Reinforcement Learning Project

A comprehensive implementation of temporal difference learning and state-of-the-art reinforcement learning algorithms.

## Features

- **Classical TD Methods**: TD(0), Q-Learning, SARSA
- **Deep RL Algorithms**: DQN, Rainbow DQN, SAC
- **Modern Libraries**: Gymnasium, Stable-Baselines3, PyTorch
- **Multiple Environments**: FrozenLake, CartPole, MountainCar, Custom GridWorld
- **Rich Visualizations**: Learning curves, value functions, Q-functions
- **CLI Interface**: Easy-to-use command-line tools
- **Comprehensive Testing**: Unit tests and benchmarks

## Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Reinforcement-Learning-Project.git
cd Reinforcement-Learning-Project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -m src.cli list-envs
```

## Quick Start

### Train a Q-Learning Agent
```bash
python -m src.cli train --algorithm qlearning --env FrozenLake-v1 --episodes 1000
```

### Train a Deep Q-Network
```bash
python -m src.cli train --algorithm dqn --env CartPole-v1 --episodes 2000
```

### Run Environment Demo
```bash
python -m src.cli demo --env FrozenLake-v1 --episodes 5 --render
```

### Benchmark All Environments
```bash
python -m src.cli benchmark --episodes 100
```

## Available Algorithms

| Algorithm | Type | Description |
|-----------|------|-------------|
| TD(0) | Classical | Temporal difference learning for state values |
| Q-Learning | Classical | Off-policy Q-value learning |
| SARSA | Classical | On-policy Q-value learning |
| DQN | Deep RL | Deep Q-Network with experience replay |
| Rainbow DQN | Deep RL | Distributional RL with prioritized replay |
| SAC | Deep RL | Soft Actor-Critic for continuous control |

## Available Environments

| Environment | Type | Description |
|-------------|------|-------------|
| FrozenLake-v1 | Discrete | Navigate icy lake to reach goal |
| CartPole-v1 | Discrete | Balance pole on cart |
| MountainCar-v0 | Discrete | Drive car up mountain |
| GridWorld | Custom | Custom grid navigation task |
| MultiArmedBandit | Custom | Multi-armed bandit problem |

## 🛠️ Usage Examples

### Python API

```python
from src.td_learning import QLearning, TDConfig
from src.envs import create_environment_suite
import gymnasium as gym

# Create environment
env_manager = create_environment_suite()
env = env_manager.create_environment('FrozenLake-v1')

# Configure training
config = TDConfig(
    alpha=0.1,
    gamma=0.99,
    epsilon=0.1,
    episodes=1000,
    env_name='FrozenLake-v1'
)

# Train agent
agent = QLearning(config, env)
results = agent.train()

# Evaluate
eval_results = agent.evaluate()
print(f"Mean reward: {eval_results['mean_reward']:.3f}")
```

### CLI Commands

```bash
# List all available environments
python -m src.cli list-envs

# Train with custom parameters
python -m src.cli train -a qlearning -e FrozenLake-v1 -n 2000 --alpha 0.05

# Train with configuration file
python -m src.cli train -c config/default.yaml

# Visualize results
python -m src.cli visualize -r results/qlearning_FrozenLake-v1/results.json

# Run benchmark
python -m src.cli benchmark -n 200
```

## Visualization

The project includes comprehensive visualization tools:

- **Learning Curves**: Episode rewards and lengths over time
- **Value Functions**: Learned state values (for discrete environments)
- **Q-Functions**: Action-value heatmaps
- **Performance Comparisons**: Cross-environment benchmarks

## Testing

Run the test suite:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=src tests/
```

## 📁 Project Structure

```
├── src/
│   ├── td_learning.py      # Classical TD algorithms
│   ├── agents.py          # Deep RL agents
│   ├── envs.py            # Environment utilities
│   └── cli.py             # Command-line interface
├── config/
│   └── default.yaml       # Default configuration
├── tests/
│   ├── test_td_learning.py
│   ├── test_agents.py
│   └── test_envs.py
├── notebooks/
│   └── examples.ipynb     # Jupyter examples
├── requirements.txt       # Dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## 🔧 Configuration

The project supports YAML configuration files. See `config/default.yaml` for all available options:

```yaml
# Example configuration
default:
  env_name: "FrozenLake-v1"
  episodes: 1000
  alpha: 0.1
  gamma: 0.99
  epsilon: 0.1
```

## Results

### Sample Training Results

| Algorithm | Environment | Mean Reward | Std Reward | Episodes |
|-----------|-------------|-------------|------------|----------|
| Q-Learning | FrozenLake-v1 | 0.85 | 0.36 | 1000 |
| DQN | CartPole-v1 | 195.2 | 45.3 | 2000 |
| SARSA | FrozenLake-v1 | 0.78 | 0.41 | 1000 |

### Learning Curves

The project automatically generates learning curve plots showing:
- Episode rewards over time
- Episode lengths over time
- Moving averages for trend analysis

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI Gym/Gymnasium for environment interfaces
- Stable-Baselines3 for modern RL algorithms
- PyTorch for deep learning capabilities
- The reinforcement learning community for research and implementations

## References

- Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning.
- Hessel, M., et al. (2018). Rainbow: Combining improvements in deep reinforcement learning.
- Haarnoja, T., et al. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning.
# Reinforcement-Learning-Project
