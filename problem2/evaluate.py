"""
Evaluation script for trained multi-agent models.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import json
import os
from multi_agent_env import MultiAgentEnv
from models import AgentDQN


class MultiAgentEvaluator:
    """
    Evaluator for analyzing trained multi-agent policies.
    """

    def __init__(self, env: MultiAgentEnv, model_A: nn.Module, model_B: nn.Module):
        """
        Initialize evaluator.

        Args:
            env: Multi-agent environment
            model_A: Trained model for Agent A
            model_B: Trained model for Agent B
        """
        self.env = env
        self.model_A = model_A
        self.model_B = model_B
        # Use CPU for small networks
        self.device = torch.device("cpu")

        # Move models to device and set to evaluation mode
        self.model_A.to(self.device)
        self.model_B.to(self.device)
        self.model_A.eval()
        self.model_B.eval()

    def run_episode(self, render: bool = False) -> Tuple[float, bool, Dict]:
        """
        Run single evaluation episode.

        Args:
            render: Whether to render environment

        Returns:
            reward: Episode reward
            success: Whether target was reached
            info: Episode statistics
        """
        obs_A, obs_B = self.env.reset()
        episode_reward = 0.0
        steps = 0
        comm_signals_A = []
        comm_signals_B = []
        positions_A = []
        positions_B = []
        
        if render:
            self.env.render()
        
        while True:
            # Greedy actions
            with torch.no_grad():
                state_A_t = torch.FloatTensor(obs_A).unsqueeze(0).to(self.device)
                state_B_t = torch.FloatTensor(obs_B).unsqueeze(0).to(self.device)
                
                q_A, comm_A = self.model_A(state_A_t)
                q_B, comm_B = self.model_B(state_B_t)
                
                action_A = q_A.argmax().item()
                action_B = q_B.argmax().item()
                comm_A_val = comm_A.item()
                comm_B_val = comm_B.item()
            
            comm_signals_A.append(comm_A_val)
            comm_signals_B.append(comm_B_val)
            positions_A.append(self.env.agent_positions[0])
            positions_B.append(self.env.agent_positions[1])
            
            (next_obs_A, next_obs_B), reward, done = self.env.step(action_A, action_B, comm_A_val, comm_B_val)
            episode_reward += reward
            steps += 1
            
            if render:
                self.env.render()
            
            if done:
                pos_A = self.env.agent_positions[0]
                pos_B = self.env.agent_positions[1]
                success = (self.env.grid[pos_A[0], pos_A[1]] == 2 and 
                          self.env.grid[pos_B[0], pos_B[1]] == 2)
                break
            
            obs_A, obs_B = next_obs_A, next_obs_B
        
        info = {
            'steps': steps,
            'comm_signals_A': comm_signals_A,
            'comm_signals_B': comm_signals_B,
            'positions_A': positions_A,
            'positions_B': positions_B
        }
        
        return episode_reward, success, info

    def evaluate_performance(self, num_episodes: int = 100) -> Dict:
        """
        Evaluate overall performance statistics.

        Args:
            num_episodes: Number of evaluation episodes

        Returns:
            Statistics dictionary
        """
        rewards = []
        successes = []
        episode_lengths = []
        
        for _ in range(num_episodes):
            reward, success, info = self.run_episode()
            rewards.append(reward)
            successes.append(success)
            episode_lengths.append(info['steps'])
        
        stats = {
            'num_episodes': num_episodes,
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'success_rate': float(np.mean(successes)),
            'mean_episode_length': float(np.mean(episode_lengths)),
            'std_episode_length': float(np.std(episode_lengths)),
            'rewards': rewards,
            'successes': successes
        }
        
        return stats

    def analyze_communication(self, num_episodes: int = 20) -> Dict:
        """
        Analyze emergent communication protocols.

        Returns:
            Communication analysis results
        """
        all_comm_A = []
        all_comm_B = []
        
        for _ in range(num_episodes):
            _, _, info = self.run_episode()
            all_comm_A.extend(info['comm_signals_A'])
            all_comm_B.extend(info['comm_signals_B'])
        
        analysis = {
            'mean_comm_A': float(np.mean(all_comm_A)),
            'mean_comm_B': float(np.mean(all_comm_B)),
            'std_comm_A': float(np.std(all_comm_A)),
            'std_comm_B': float(np.std(all_comm_B)),
            'comm_correlation': float(np.corrcoef(all_comm_A, all_comm_B)[0, 1]) if len(all_comm_A) > 1 else 0.0,
            'comm_range_A': [float(np.min(all_comm_A)), float(np.max(all_comm_A))],
            'comm_range_B': [float(np.min(all_comm_B)), float(np.max(all_comm_B))]
        }
        
        return analysis

    def visualize_trajectory(self, save_path: str = 'results/trajectory.png') -> None:
        """
        Visualize agent trajectories in an episode.

        Args:
            save_path: Path to save visualization
        """
        _, _, info = self.run_episode()
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Plot grid
        grid_size = self.env.grid_size
        for row in range(grid_size[0]):
            for col in range(grid_size[1]):
                if self.env.grid[row, col] == 1:  # Obstacle
                    ax.add_patch(plt.Rectangle((col-0.5, row-0.5), 1, 1, 
                                             facecolor='black', edgecolor='gray'))
                elif self.env.grid[row, col] == 2:  # Target
                    ax.add_patch(plt.Rectangle((col-0.5, row-0.5), 1, 1,
                                             facecolor='green', edgecolor='gray', alpha=0.5))
        
        # Plot trajectories
        pos_A = np.array(info['positions_A'])
        pos_B = np.array(info['positions_B'])
        
        ax.plot(pos_A[:, 1], pos_A[:, 0], 'b-', label='Agent A', linewidth=2)
        ax.plot(pos_B[:, 1], pos_B[:, 0], 'r-', label='Agent B', linewidth=2)
        ax.scatter(pos_A[0, 1], pos_A[0, 0], c='blue', s=100, marker='o', label='Start A', zorder=5)
        ax.scatter(pos_B[0, 1], pos_B[0, 0], c='red', s=100, marker='o', label='Start B', zorder=5)
        ax.scatter(pos_A[-1, 1], pos_A[-1, 0], c='blue', s=100, marker='*', label='End A', zorder=5)
        ax.scatter(pos_B[-1, 1], pos_B[-1, 0], c='red', s=100, marker='*', label='End B', zorder=5)
        
        ax.set_xlim(-0.5, grid_size[1] - 0.5)
        ax.set_ylim(grid_size[0] - 0.5, -0.5)
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        ax.set_title('Agent Trajectories', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_communication_heatmap(self, save_path: str = 'results/comm_heatmap.png') -> None:
        """
        Create heatmap of communication signals across grid positions.

        Args:
            save_path: Path to save figure
        """
        # Sample communication at different positions
        comm_map_A = np.zeros(self.env.grid_size)
        comm_map_B = np.zeros(self.env.grid_size)
        counts = np.zeros(self.env.grid_size)
        
        for _ in range(50):  # Sample multiple episodes
            obs_A, obs_B = self.env.reset()
            for _ in range(20):  # Sample first 20 steps
                with torch.no_grad():
                    state_A_t = torch.FloatTensor(obs_A).unsqueeze(0).to(self.device)
                    state_B_t = torch.FloatTensor(obs_B).unsqueeze(0).to(self.device)
                    _, comm_A = self.model_A(state_A_t)
                    _, comm_B = self.model_B(state_B_t)
                
                pos_A = self.env.agent_positions[0]
                pos_B = self.env.agent_positions[1]
                
                comm_map_A[pos_A[0], pos_A[1]] += comm_A.item()
                comm_map_B[pos_B[0], pos_B[1]] += comm_B.item()
                counts[pos_A[0], pos_A[1]] += 1
                counts[pos_B[0], pos_B[1]] += 1
                
                action_A = np.random.randint(0, 5)
                action_B = np.random.randint(0, 5)
                (obs_A, obs_B), _, done = self.env.step(action_A, action_B, comm_A.item(), comm_B.item())
                if done:
                    break
        
        # Normalize
        comm_map_A = np.divide(comm_map_A, counts, out=np.zeros_like(comm_map_A), where=counts!=0)
        comm_map_B = np.divide(comm_map_B, counts, out=np.zeros_like(comm_map_B), where=counts!=0)
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        im1 = axes[0].imshow(comm_map_A, cmap='hot', aspect='auto')
        axes[0].set_title('Agent A Communication Heatmap', fontsize=12)
        axes[0].set_xlabel('Column')
        axes[0].set_ylabel('Row')
        plt.colorbar(im1, ax=axes[0])
        
        im2 = axes[1].imshow(comm_map_B, cmap='hot', aspect='auto')
        axes[1].set_title('Agent B Communication Heatmap', fontsize=12)
        axes[1].set_xlabel('Column')
        axes[1].set_ylabel('Row')
        plt.colorbar(im2, ax=axes[1])
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def test_generalization(self, num_configs: int = 10) -> Dict:
        """
        Test generalization to new environment configurations.

        Args:
            num_configs: Number of test configurations

        Returns:
            Generalization performance statistics
        """
        success_rates = []
        
        for _ in range(num_configs):
            # Create new environment with different configuration
            new_env = MultiAgentEnv(grid_size=self.env.grid_size, 
                                   max_steps=self.env.max_steps, 
                                   seed=None)  # Random seed for new config
            self.env = new_env
            
            # Evaluate on this configuration
            stats = self.evaluate_performance(num_episodes=20)
            success_rates.append(stats['success_rate'])
        
        return {
            'num_configs': num_configs,
            'mean_success_rate': float(np.mean(success_rates)),
            'std_success_rate': float(np.std(success_rates)),
            'success_rates': success_rates
        }


def load_trained_models(checkpoint_path: str, input_dim: int = 11, hidden_dim: int = 64) -> Tuple[nn.Module, nn.Module, str]:
    """
    Load trained agent models from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        input_dim: Input dimension for model
        hidden_dim: Hidden dimension for model

    Returns:
        model_A: Agent A's trained model
        model_B: Agent B's trained model
        mode: Training mode from checkpoint
    """
    model_A = AgentDQN(input_dim=input_dim, hidden_dim=hidden_dim, num_actions=5)
    model_B = AgentDQN(input_dim=input_dim, hidden_dim=hidden_dim, num_actions=5)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_A.load_state_dict(checkpoint['network_A'])
    model_B.load_state_dict(checkpoint['network_B'])
    
    # Extract mode from checkpoint or infer from path
    mode = checkpoint.get('mode', 'full')
    if mode == 'full' and 'independent' in checkpoint_path:
        mode = 'independent'
    elif mode == 'full' and '/comm/' in checkpoint_path:
        mode = 'comm'
    
    return model_A, model_B, mode


def create_evaluation_report(results: Dict, save_path: str = 'results/evaluation_report.json') -> None:
    """
    Create comprehensive evaluation report.

    Args:
        results: Evaluation results
        save_path: Path to save report
    """
    def convert_to_serializable(obj):
        """Convert numpy types and other non-serializable objects to Python native types."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    serializable_results = convert_to_serializable(results)
    with open(save_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)


def main():
    """
    Run full evaluation suite on trained models.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Multi-Agent DQN')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file')
    parser.add_argument('--num_episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render episodes')
    parser.add_argument('--input_dim', type=int, default=11,
                       help='Input dimension')
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden dimension')
    parser.add_argument('--grid_size', type=int, nargs=2, default=[10, 10],
                       help='Grid dimensions')
    parser.add_argument('--max_steps', type=int, default=50,
                       help='Max steps per episode')
    
    args = parser.parse_args()
    
    # Load models
    print(f"Loading models from {args.checkpoint}...")
    model_A, model_B, mode = load_trained_models(args.checkpoint, args.input_dim, args.hidden_dim)
    print(f"Detected mode: {mode}")
    
    # Create environment
    env = MultiAgentEnv(grid_size=tuple(args.grid_size), max_steps=args.max_steps)
    
    # Initialize evaluator
    evaluator = MultiAgentEvaluator(env, model_A, model_B)
    
    # Run evaluations
    print("Running performance evaluation...")
    perf_results = evaluator.evaluate_performance(num_episodes=args.num_episodes)
    
    print("Analyzing communication...")
    comm_results = evaluator.analyze_communication(num_episodes=20)
    
    print("Testing generalization...")
    gen_results = evaluator.test_generalization(num_configs=10)
    
    # Create mode-specific evaluation directory
    eval_dir = f'results/{mode}/evaluation_results'
    os.makedirs(eval_dir, exist_ok=True)
    
    # Create visualizations
    print("Creating visualizations...")
    evaluator.visualize_trajectory(f'{eval_dir}/trajectories.png')
    evaluator.plot_communication_heatmap(f'{eval_dir}/communication_heatmap.png')
    
    # Generate report
    report = {
        'mode': mode,
        'performance': perf_results,
        'communication': comm_results,
        'generalization': gen_results
    }
    
    create_evaluation_report(report, f'{eval_dir}/performance.json')
    create_evaluation_report(comm_results, f'{eval_dir}/communication_analysis.json')
    
    print("\nEvaluation Results:")
    print(f"Mode: {mode}")
    print(f"Success Rate: {perf_results['success_rate']:.2%}")
    print(f"Mean Reward: {perf_results['mean_reward']:.2f}")
    print(f"Mean Episode Length: {perf_results['mean_episode_length']:.1f}")
    print(f"\nCommunication Analysis:")
    print(f"Mean Comm A: {comm_results['mean_comm_A']:.3f}")
    print(f"Mean Comm B: {comm_results['mean_comm_B']:.3f}")
    print(f"Correlation: {comm_results['comm_correlation']:.3f}")
    print(f"\nGeneralization:")
    print(f"Mean Success Rate: {gen_results['mean_success_rate']:.2%}")
    
    print(f"\nResults saved to {eval_dir}/")


if __name__ == '__main__':
    main()