"""
Command Line Interface for RL Training and Evaluation

This module provides a comprehensive CLI for training, evaluating, and visualizing
reinforcement learning agents across different environments and algorithms.
"""

import click
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.text import Text

from src.td_learning import TDZero, QLearning, SARSA, TDConfig, Visualizer, ModernRLTrainer
from src.agents import DQNAgent, RainbowDQNAgent, SACAgent
from src.envs import EnvironmentManager, create_environment_suite, benchmark_environment

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

console = Console()


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--config', '-c', type=click.Path(exists=True), help='Configuration file path')
@click.pass_context
def cli(ctx, verbose, config):
    """Modern Reinforcement Learning Training Suite"""
    ctx.ensure_object(dict)
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if config:
        with open(config, 'r') as f:
            ctx.obj['config'] = yaml.safe_load(f)
    else:
        ctx.obj['config'] = {}


@cli.command()
@click.option('--algorithm', '-a', type=click.Choice(['td0', 'qlearning', 'sarsa', 'dqn', 'rainbow', 'sac']), 
              default='qlearning', help='Algorithm to train')
@click.option('--env', '-e', type=str, default='FrozenLake-v1', help='Environment name')
@click.option('--episodes', '-n', type=int, default=1000, help='Number of training episodes')
@click.option('--alpha', type=float, default=0.1, help='Learning rate')
@click.option('--gamma', type=float, default=0.99, help='Discount factor')
@click.option('--epsilon', type=float, default=0.1, help='Exploration rate')
@click.option('--output', '-o', type=click.Path(), help='Output directory for results')
@click.option('--render', is_flag=True, help='Render environment during training')
@click.pass_context
def train(ctx, algorithm, env, episodes, alpha, gamma, epsilon, output, render):
    """Train a reinforcement learning agent"""
    
    console.print(Panel.fit(f"[bold blue]Training {algorithm.upper()} on {env}[/bold blue]"))
    
    # Create environment manager
    env_manager = create_environment_suite()
    
    try:
        environment = env_manager.create_environment(env)
    except Exception as e:
        console.print(f"[red]Error creating environment: {e}[/red]")
        return
    
    # Setup output directory
    if output:
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = Path(f"results/{algorithm}_{env}")
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Configure training
    config = TDConfig(
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        episodes=episodes,
        env_name=env,
        render_mode='human' if render else None
    )
    
    # Train agent
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        
        if algorithm in ['td0', 'qlearning', 'sarsa']:
            # Classical TD methods
            if algorithm == 'td0':
                agent = TDZero(config, environment)
            elif algorithm == 'qlearning':
                agent = QLearning(config, environment)
            elif algorithm == 'sarsa':
                agent = SARSA(config, environment)
            
            task = progress.add_task("Training...", total=episodes)
            
            # Train with progress tracking
            for episode in range(episodes):
                state, _ = environment.reset()
                episode_reward = 0
                episode_length = 0
                
                while True:
                    action = agent.epsilon_greedy_policy(state)
                    next_state, reward, terminated, truncated, _ = environment.step(action)
                    done = terminated or truncated
                    
                    agent.update(state, action, reward, next_state, done)
                    
                    episode_reward += reward
                    episode_length += 1
                    state = next_state
                    
                    if done:
                        break
                
                agent.episode_rewards.append(episode_reward)
                agent.episode_lengths.append(episode_length)
                
                progress.update(task, advance=1)
                
                if episode % 100 == 0:
                    avg_reward = np.mean(agent.episode_rewards[-100:])
                    progress.console.print(f"Episode {episode}: Avg Reward = {avg_reward:.3f}")
        
        elif algorithm in ['dqn', 'rainbow']:
            # Deep RL methods
            state_dim = environment.observation_space.n if hasattr(environment.observation_space, 'n') else environment.observation_space.shape[0]
            action_dim = environment.action_space.n
            
            if algorithm == 'dqn':
                agent = DQNAgent(state_dim, action_dim)
            elif algorithm == 'rainbow':
                agent = RainbowDQNAgent(state_dim, action_dim)
            
            task = progress.add_task("Training...", total=episodes)
            
            for episode in range(episodes):
                state, _ = environment.reset()
                episode_reward = 0
                
                while True:
                    action = agent.select_action(state)
                    next_state, reward, terminated, truncated, _ = environment.step(action)
                    done = terminated or truncated
                    
                    agent.store_transition(state, action, reward, next_state, done)
                    loss = agent.train()
                    
                    episode_reward += reward
                    state = next_state
                    
                    if done:
                        break
                
                progress.update(task, advance=1)
                
                if episode % 100 == 0:
                    progress.console.print(f"Episode {episode}: Reward = {episode_reward:.3f}, Loss = {loss:.3f}")
    
    # Evaluate agent
    console.print("\n[bold green]Evaluating trained agent...[/bold green]")
    
    if algorithm in ['td0', 'qlearning', 'sarsa']:
        eval_results = agent.evaluate()
        
        # Save results
        results = {
            'algorithm': algorithm,
            'environment': env,
            'config': {
                'alpha': alpha,
                'gamma': gamma,
                'epsilon': epsilon,
                'episodes': episodes
            },
            'training_rewards': agent.episode_rewards,
            'training_lengths': agent.episode_lengths,
            'evaluation': eval_results
        }
        
        with open(output_path / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Display results
        table = Table(title="Training Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        
        table.add_row("Mean Reward", f"{eval_results['mean_reward']:.3f}")
        table.add_row("Std Reward", f"{eval_results['std_reward']:.3f}")
        table.add_row("Mean Length", f"{eval_results['mean_length']:.3f}")
        table.add_row("Std Length", f"{eval_results['std_length']:.3f}")
        
        console.print(table)
        
        # Generate visualizations
        visualizer = Visualizer()
        visualizer.plot_learning_curves(agent.episode_rewards, agent.episode_lengths)
        
        if hasattr(agent, 'V'):
            visualizer.plot_value_function(agent.V, env)
        if hasattr(agent, 'Q'):
            visualizer.plot_q_function(agent.Q, env)
    
    environment.close()
    console.print(f"[green]Training completed! Results saved to {output_path}[/green]")


@cli.command()
@click.option('--env', '-e', type=str, default='FrozenLake-v1', help='Environment name')
@click.option('--episodes', '-n', type=int, default=100, help='Number of evaluation episodes')
@click.option('--model', '-m', type=click.Path(exists=True), help='Path to trained model')
@click.pass_context
def evaluate(ctx, env, episodes, model):
    """Evaluate a trained agent"""
    
    console.print(Panel.fit(f"[bold blue]Evaluating agent on {env}[/bold blue]"))
    
    # This would load and evaluate a trained model
    # Implementation depends on the specific model format
    console.print("[yellow]Model evaluation not yet implemented[/yellow]")


@cli.command()
@click.option('--env', '-e', type=str, default='FrozenLake-v1', help='Environment name')
@click.option('--episodes', '-n', type=int, default=100, help='Number of episodes to run')
@click.option('--render', is_flag=True, help='Render environment')
@click.pass_context
def demo(ctx, env, episodes, render):
    """Run a demonstration of the environment"""
    
    console.print(Panel.fit(f"[bold blue]Demonstrating {env}[/bold blue]"))
    
    env_manager = create_environment_suite()
    
    try:
        environment = env_manager.create_environment(env)
    except Exception as e:
        console.print(f"[red]Error creating environment: {e}[/red]")
        return
    
    console.print(f"Environment: {env}")
    console.print(f"Observation space: {environment.observation_space}")
    console.print(f"Action space: {environment.action_space}")
    
    episode_rewards = []
    
    for episode in range(episodes):
        state, _ = environment.reset()
        episode_reward = 0
        step = 0
        
        console.print(f"\n[bold]Episode {episode + 1}[/bold]")
        
        while step < 100:  # Limit steps for demo
            action = environment.action_space.sample()
            next_state, reward, terminated, truncated, info = environment.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            step += 1
            
            if render and episode < 3:  # Only render first few episodes
                console.print(f"  Step {step}: Action={action}, Reward={reward:.2f}, Done={done}")
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        console.print(f"Episode {episode + 1} completed: {step} steps, reward = {episode_reward:.2f}")
    
    # Summary statistics
    console.print(f"\n[bold green]Demo Summary:[/bold green]")
    console.print(f"Mean reward: {np.mean(episode_rewards):.3f}")
    console.print(f"Std reward: {np.std(episode_rewards):.3f}")
    console.print(f"Min reward: {np.min(episode_rewards):.3f}")
    console.print(f"Max reward: {np.max(episode_rewards):.3f}")
    
    environment.close()


@cli.command()
@click.option('--episodes', '-n', type=int, default=50, help='Number of episodes per environment')
@click.pass_context
def benchmark(ctx, episodes):
    """Benchmark all available environments"""
    
    console.print(Panel.fit("[bold blue]Benchmarking Environments[/bold blue]"))
    
    env_manager = create_environment_suite()
    results = {}
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        
        task = progress.add_task("Benchmarking...", total=len(env_manager.list_environments()))
        
        for env_name in env_manager.list_environments():
            try:
                environment = env_manager.create_environment(env_name)
                env_results = benchmark_environment(environment, episodes)
                results[env_name] = env_results
                environment.close()
                
                progress.console.print(f"Completed {env_name}: {env_results['mean_reward']:.3f} ± {env_results['std_reward']:.3f}")
                
            except Exception as e:
                progress.console.print(f"[red]Error benchmarking {env_name}: {e}[/red]")
                results[env_name] = {'error': str(e)}
            
            progress.update(task, advance=1)
    
    # Display results table
    table = Table(title="Environment Benchmark Results")
    table.add_column("Environment", style="cyan")
    table.add_column("Mean Reward", style="green")
    table.add_column("Std Reward", style="yellow")
    table.add_column("Mean Length", style="blue")
    table.add_column("Std Length", style="magenta")
    
    for env_name, result in results.items():
        if 'error' not in result:
            table.add_row(
                env_name,
                f"{result['mean_reward']:.3f}",
                f"{result['std_reward']:.3f}",
                f"{result['mean_length']:.3f}",
                f"{result['std_length']:.3f}"
            )
        else:
            table.add_row(env_name, "ERROR", "ERROR", "ERROR", "ERROR")
    
    console.print(table)
    
    # Save results
    with open('benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    console.print("[green]Benchmark completed! Results saved to benchmark_results.json[/green]")


@cli.command()
@click.option('--results', '-r', type=click.Path(exists=True), help='Path to results JSON file')
@click.option('--output', '-o', type=click.Path(), help='Output directory for plots')
@click.pass_context
def visualize(ctx, results, output):
    """Visualize training results"""
    
    if not results:
        console.print("[red]Please provide a results file with --results[/red]")
        return
    
    with open(results, 'r') as f:
        data = json.load(f)
    
    console.print(Panel.fit(f"[bold blue]Visualizing Results for {data['algorithm']}[/bold blue]"))
    
    # Create visualizations
    visualizer = Visualizer()
    
    if 'training_rewards' in data and 'training_lengths' in data:
        visualizer.plot_learning_curves(data['training_rewards'], data['training_lengths'])
    
    if output:
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)
        console.print(f"[green]Plots saved to {output_path}[/green]")


@cli.command()
def list_envs():
    """List all available environments"""
    
    console.print(Panel.fit("[bold blue]Available Environments[/bold blue]"))
    
    env_manager = create_environment_suite()
    
    table = Table(title="Environment Information")
    table.add_column("Name", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("Observation Space", style="yellow")
    table.add_column("Action Space", style="blue")
    
    for env_name in env_manager.list_environments():
        try:
            info = env_manager.get_environment_info(env_name)
            table.add_row(
                env_name,
                "Gymnasium" if env_name in ['CartPole-v1', 'MountainCar-v0', 'FrozenLake-v1'] else "Custom",
                str(info['observation_space']),
                str(info['action_space'])
            )
        except Exception as e:
            table.add_row(env_name, "Error", str(e), "Error")
    
    console.print(table)


if __name__ == '__main__':
    cli()
