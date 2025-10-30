"""
Logging and Monitoring Utilities

This module provides comprehensive logging, monitoring, and checkpointing
capabilities for reinforcement learning training sessions.
"""

import logging
import os
import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Union
from datetime import datetime
import numpy as np
import torch

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class Logger:
    """Comprehensive logging utility for RL training."""
    
    def __init__(self, log_dir: str = "logs", experiment_name: Optional[str] = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        if experiment_name is None:
            experiment_name = f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.experiment_name = experiment_name
        self.experiment_dir = self.log_dir / experiment_name
        self.experiment_dir.mkdir(exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        # Initialize monitoring tools
        self.tensorboard_writer = None
        self.wandb_run = None
        
    def setup_logging(self):
        """Setup file and console logging."""
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Setup file handler
        log_file = self.experiment_dir / "training.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        
        # Setup console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        
        # Setup logger
        self.logger = logging.getLogger(self.experiment_name)
        self.logger.setLevel(logging.INFO)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
    def setup_tensorboard(self):
        """Setup TensorBoard logging."""
        if TENSORBOARD_AVAILABLE:
            tb_dir = self.experiment_dir / "tensorboard"
            self.tensorboard_writer = SummaryWriter(str(tb_dir))
            self.logger.info(f"TensorBoard logging enabled: {tb_dir}")
        else:
            self.logger.warning("TensorBoard not available. Install with: pip install tensorboard")
    
    def setup_wandb(self, project: str = "rl-project", config: Optional[Dict[str, Any]] = None):
        """Setup Weights & Biases logging."""
        if WANDB_AVAILABLE:
            self.wandb_run = wandb.init(
                project=project,
                name=self.experiment_name,
                config=config,
                dir=str(self.experiment_dir)
            )
            self.logger.info(f"Weights & Biases logging enabled: {self.wandb_run.url}")
        else:
            self.logger.warning("Weights & Biases not available. Install with: pip install wandb")
    
    def log_scalar(self, name: str, value: float, step: int):
        """Log a scalar value."""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar(name, value, step)
        
        # Weights & Biases
        if self.wandb_run:
            wandb.log({name: value}, step=step)
        
        # File logging
        self.logger.info(f"Step {step}: {name} = {value:.4f}")
    
    def log_scalars(self, scalars: Dict[str, float], step: int):
        """Log multiple scalar values."""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalars("metrics", scalars, step)
        
        # Weights & Biases
        if self.wandb_run:
            wandb.log(scalars, step=step)
        
        # File logging
        metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in scalars.items()])
        self.logger.info(f"Step {step}: {metrics_str}")
    
    def log_histogram(self, name: str, values: np.ndarray, step: int):
        """Log a histogram."""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_histogram(name, values, step)
        
        # Weights & Biases
        if self.wandb_run:
            wandb.log({name: wandb.Histogram(values)}, step=step)
    
    def log_image(self, name: str, image: np.ndarray, step: int):
        """Log an image."""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_image(name, image, step)
        
        # Weights & Biases
        if self.wandb_run:
            wandb.log({name: wandb.Image(image)}, step=step)
    
    def log_text(self, name: str, text: str, step: int):
        """Log text."""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_text(name, text, step)
        
        # Weights & Biases
        if self.wandb_run:
            wandb.log({name: text}, step=step)
    
    def save_checkpoint(self, model: Any, step: int, metadata: Optional[Dict[str, Any]] = None):
        """Save model checkpoint."""
        checkpoint_dir = self.experiment_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_{step}.pkl"
        
        checkpoint_data = {
            'step': step,
            'model': model,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat()
        }
        
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Also save latest checkpoint
        latest_path = checkpoint_dir / "latest.pkl"
        with open(latest_path, 'wb') as f:
            pickle.dump(checkpoint_data, f)
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
        """Load model checkpoint."""
        with open(checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
        return checkpoint_data
    
    def save_config(self, config: Dict[str, Any]):
        """Save configuration to file."""
        config_path = self.experiment_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Configuration saved: {config_path}")
    
    def save_results(self, results: Dict[str, Any]):
        """Save training results to file."""
        results_path = self.experiment_dir / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Results saved: {results_path}")
    
    def close(self):
        """Close logging resources."""
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        if self.wandb_run:
            wandb.finish()
        
        self.logger.info("Logging session closed")


class CheckpointManager:
    """Manager for model checkpoints."""
    
    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def save_model(self, model: Any, name: str, metadata: Optional[Dict[str, Any]] = None):
        """Save model with metadata."""
        checkpoint_data = {
            'model': model,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat()
        }
        
        checkpoint_path = self.checkpoint_dir / f"{name}.pkl"
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        return checkpoint_path
    
    def load_model(self, name: str) -> Dict[str, Any]:
        """Load model with metadata."""
        checkpoint_path = self.checkpoint_dir / f"{name}.pkl"
        with open(checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        return checkpoint_data
    
    def list_checkpoints(self) -> list:
        """List available checkpoints."""
        return list(self.checkpoint_dir.glob("*.pkl"))


class MetricsTracker:
    """Track and aggregate training metrics."""
    
    def __init__(self):
        self.metrics = {}
        self.history = {}
    
    def update(self, metrics: Dict[str, float]):
        """Update metrics."""
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = []
                self.history[key] = []
            
            self.metrics[key].append(value)
            self.history[key].append(value)
    
    def get_average(self, key: str, window: int = 100) -> float:
        """Get average of recent values."""
        if key not in self.metrics:
            return 0.0
        
        values = self.metrics[key]
        if len(values) < window:
            return np.mean(values)
        
        return np.mean(values[-window:])
    
    def get_best(self, key: str) -> float:
        """Get best value for a metric."""
        if key not in self.metrics:
            return 0.0
        
        return max(self.metrics[key])
    
    def get_latest(self, key: str) -> float:
        """Get latest value for a metric."""
        if key not in self.metrics:
            return 0.0
        
        return self.metrics[key][-1]
    
    def reset(self):
        """Reset all metrics."""
        self.metrics = {}
        self.history = {}
    
    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for all metrics."""
        summary = {}
        
        for key, values in self.metrics.items():
            if values:
                summary[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'latest': values[-1],
                    'count': len(values)
                }
        
        return summary


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Setup basic logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )
    
    return logging.getLogger(__name__)


if __name__ == "__main__":
    # Example usage
    logger = Logger("test_logs", "example_experiment")
    
    # Setup monitoring
    logger.setup_tensorboard()
    logger.setup_wandb(project="test-project")
    
    # Log some metrics
    for step in range(10):
        logger.log_scalar("reward", np.random.random(), step)
        logger.log_scalar("loss", np.random.random(), step)
    
    # Save a checkpoint
    dummy_model = {"weights": np.random.random(10)}
    logger.save_checkpoint(dummy_model, step=10)
    
    # Close logging
    logger.close()
    
    print("Logging example completed!")
