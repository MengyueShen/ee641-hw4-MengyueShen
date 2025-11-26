"""
Training script for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import argparse
import json
import os
import random
from typing import Tuple, Optional
from multi_agent_env import MultiAgentEnv
from models import AgentDQN
from replay_buffer import ReplayBuffer


def apply_observation_mask(obs: np.ndarray, mode: str) -> np.ndarray:
    """
    Apply masking to observation based on ablation mode.

    Args:
        obs: 11-dimensional observation vector
        mode: One of 'independent', 'comm', 'full'

    Returns:
        Masked observation
    """
    masked_obs = obs.copy()
    if mode == 'independent':
        masked_obs[9] = 0.0  # Communication signal
        masked_obs[10] = 0.0  # Distance
    elif mode == 'comm':
        masked_obs[10] = 0.0  # Distance only
    # 'full': No masking
    return masked_obs


class MultiAgentTrainer:
    """
    Trainer for multi-agent DQN system.

    Handles training loop, exploration, and network updates.
    """

    def __init__(self, env: MultiAgentEnv, args):
        """
        Initialize trainer.

        Args:
            env: Multi-agent environment
            args: Training arguments
        """
        self.env = env
        self.args = args

        # Use CPU for small networks
        self.device = torch.device("cpu")
        
        # Create mode-specific result directories
        self.results_dir = f'results/{args.mode}'
        self.models_dir = f'{self.results_dir}/agent_models'
        self.logs_dir = f'{self.results_dir}/training_logs'
        
        # Use unified 11-dimensional observation space for all modes
        # Information availability is controlled through input masking
        input_dim = 11  # Always 11-dimensional: 9 grid + 1 comm + 1 distance

        # Initialize networks for both agents (same architecture for all modes)
        self.network_A = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        self.network_B = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        
        # Initialize target networks
        self.target_network_A = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        self.target_network_B = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        self.target_network_A.load_state_dict(self.network_A.state_dict())
        self.target_network_B.load_state_dict(self.network_B.state_dict())
        
        # Initialize optimizers
        self.optimizer_A = optim.Adam(self.network_A.parameters(), lr=args.lr)
        self.optimizer_B = optim.Adam(self.network_B.parameters(), lr=args.lr)
        
        # Initialize replay buffer
        self.replay_buffer = ReplayBuffer(capacity=10000, seed=args.seed)
        
        # Initialize epsilon
        self.epsilon = args.epsilon_start
        
        # Training statistics
        self.step_count = 0

    def select_action(self, state: np.ndarray, network: nn.Module,
                      epsilon: float) -> Tuple[int, float]:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Agent observation (11-dimensional, may need masking)
            network: Agent's DQN
            epsilon: Exploration probability

        Returns:
            action: Selected action
            comm_signal: Communication signal
        """
        # Apply observation masking
        masked_state = apply_observation_mask(state, self.args.mode)
        
        if np.random.random() < epsilon:
            # Random action
            action = np.random.randint(0, 5)
        else:
            # Greedy action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(masked_state).unsqueeze(0).to(self.device)
                q_values, _ = network(state_tensor)
                action = q_values.argmax().item()
        
        # Always get communication signal
        with torch.no_grad():
            state_tensor = torch.FloatTensor(masked_state).unsqueeze(0).to(self.device)
            _, comm_signal = network(state_tensor)
            comm_signal = comm_signal.item()
        
        return action, comm_signal

    def update_networks(self, batch_size: int) -> float:
        """
        Sample batch and update both agent networks.

        Args:
            batch_size: Size of training batch

        Returns:
            loss: Combined loss value
        """
        if len(self.replay_buffer) < batch_size:
            return 0.0
        
        # Sample batch
        batch = self.replay_buffer.sample(batch_size)
        (state_A_batch, state_B_batch, action_A_batch, action_B_batch,
         comm_A_batch, comm_B_batch, reward_batch,
         next_state_A_batch, next_state_B_batch, done_batch) = batch
        
        # Apply masking
        state_A_batch = np.array([apply_observation_mask(s, self.args.mode) for s in state_A_batch])
        state_B_batch = np.array([apply_observation_mask(s, self.args.mode) for s in state_B_batch])
        next_state_A_batch = np.array([apply_observation_mask(s, self.args.mode) for s in next_state_A_batch])
        next_state_B_batch = np.array([apply_observation_mask(s, self.args.mode) for s in next_state_B_batch])
        
        # Convert to tensors
        state_A_t = torch.FloatTensor(state_A_batch).to(self.device)
        state_B_t = torch.FloatTensor(state_B_batch).to(self.device)
        action_A_t = torch.LongTensor(action_A_batch).to(self.device)
        action_B_t = torch.LongTensor(action_B_batch).to(self.device)
        reward_t = torch.FloatTensor(reward_batch).to(self.device)
        next_state_A_t = torch.FloatTensor(next_state_A_batch).to(self.device)
        next_state_B_t = torch.FloatTensor(next_state_B_batch).to(self.device)
        done_t = torch.FloatTensor(done_batch).to(self.device)
        
        # Compute Q-values for current states
        q_values_A, _ = self.network_A(state_A_t)
        q_values_B, _ = self.network_B(state_B_t)
        q_A = q_values_A.gather(1, action_A_t.unsqueeze(1)).squeeze(1)
        q_B = q_values_B.gather(1, action_B_t.unsqueeze(1)).squeeze(1)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values_A, _ = self.target_network_A(next_state_A_t)
            next_q_values_B, _ = self.target_network_B(next_state_B_t)
            next_q_A = next_q_values_A.max(1)[0]
            next_q_B = next_q_values_B.max(1)[0]
            target_A = reward_t + self.args.gamma * next_q_A * (1 - done_t)
            target_B = reward_t + self.args.gamma * next_q_B * (1 - done_t)
        
        # Calculate TD loss
        loss_A = F.mse_loss(q_A, target_A)
        loss_B = F.mse_loss(q_B, target_B)
        total_loss = loss_A + loss_B
        
        # Backpropagate and update
        self.optimizer_A.zero_grad()
        self.optimizer_B.zero_grad()
        total_loss.backward()
        self.optimizer_A.step()
        self.optimizer_B.step()
        
        return total_loss.item()

    def train_episode(self) -> Tuple[float, bool]:
        """
        Run one training episode.

        Returns:
            episode_reward: Total reward for episode
            success: Whether agents reached target
        """
        obs_A, obs_B = self.env.reset()
        episode_reward = 0.0
        success = False
        
        while True:
            # Select actions
            action_A, comm_A = self.select_action(obs_A, self.network_A, self.epsilon)
            action_B, comm_B = self.select_action(obs_B, self.network_B, self.epsilon)
            
            # Execute actions
            (next_obs_A, next_obs_B), reward, done = self.env.step(action_A, action_B, comm_A, comm_B)
            
            # Store transition
            self.replay_buffer.push(obs_A, obs_B, action_A, action_B,
                                   comm_A, comm_B, reward,
                                   next_obs_A, next_obs_B, done)
            
            episode_reward += reward
            
            # Update networks
            if len(self.replay_buffer) >= self.args.batch_size:
                self.update_networks(self.args.batch_size)
                self.step_count += 1
                
                # Update target networks
                if self.step_count % self.args.target_update == 0:
                    self.target_network_A.load_state_dict(self.network_A.state_dict())
                    self.target_network_B.load_state_dict(self.network_B.state_dict())
            
            if done:
                # Check if both agents reached target
                pos_A = self.env.agent_positions[0]
                pos_B = self.env.agent_positions[1]
                success = (self.env.grid[pos_A[0], pos_A[1]] == 2 and 
                          self.env.grid[pos_B[0], pos_B[1]] == 2)
                break
            
            obs_A, obs_B = next_obs_A, next_obs_B
        
        return episode_reward, success

    def train(self) -> None:
        """
        Main training loop.
        """
        # Create mode-specific results directories
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Initialize logging
        episode_rewards = []
        success_rates = []
        best_success_rate = 0.0
        
        print("Starting training...")
        print(f"Mode: {self.args.mode}")
        print(f"Results directory: {self.results_dir}")
        print(f"Total episodes: {self.args.num_episodes}")
        
        for episode in range(self.args.num_episodes):
            # Run episode
            episode_reward, success = self.train_episode()
            episode_rewards.append(episode_reward)
            
            # Update epsilon
            self.epsilon = max(self.args.epsilon_end, 
                             self.epsilon * self.args.epsilon_decay)
            
            # Track success rate (last 100 episodes)
            if success:
                success_rates.append(1.0)
            else:
                success_rates.append(0.0)
            
            recent_success_rate = np.mean(success_rates[-100:]) if len(success_rates) >= 100 else np.mean(success_rates)
            
            # Log progress
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode+1}/{self.args.num_episodes} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"Success Rate: {recent_success_rate:.2%} | "
                      f"Epsilon: {self.epsilon:.3f}")
            
            # Save checkpoints
            if (episode + 1) % self.args.save_freq == 0:
                checkpoint = {
                    'episode': episode + 1,
                    'network_A': self.network_A.state_dict(),
                    'network_B': self.network_B.state_dict(),
                    'optimizer_A': self.optimizer_A.state_dict(),
                    'optimizer_B': self.optimizer_B.state_dict(),
                    'epsilon': self.epsilon,
                    'success_rate': recent_success_rate,
                    'mode': self.args.mode
                }
                torch.save(checkpoint, f'{self.models_dir}/checkpoint_ep{episode+1}.pth')
                
                # Save best model
                if recent_success_rate > best_success_rate:
                    best_success_rate = recent_success_rate
                    torch.save(checkpoint, f'{self.models_dir}/best_checkpoint.pth')
        
        # Save final models
        final_checkpoint = {
            'network_A': self.network_A.state_dict(),
            'network_B': self.network_B.state_dict(),
            'optimizer_A': self.optimizer_A.state_dict(),
            'optimizer_B': self.optimizer_B.state_dict(),
            'mode': self.args.mode
        }
        torch.save(final_checkpoint, f'{self.models_dir}/final_checkpoint.pth')
        
        # Save TorchScript models
        self.network_A.eval()
        self.network_B.eval()
        scripted_A = torch.jit.script(self.network_A)
        scripted_B = torch.jit.script(self.network_B)
        scripted_A.save(f'{self.models_dir}/agent_A.pt')
        scripted_B.save(f'{self.models_dir}/agent_B.pt')
        
        # Save training logs
        logs = {
            'mode': self.args.mode,
            'episode_rewards': episode_rewards,
            'success_rates': success_rates,
            'final_success_rate': recent_success_rate
        }
        with open(f'{self.logs_dir}/training_history.json', 'w') as f:
            json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) 
                      for k, v in logs.items()}, f)
        
        print(f"\nTraining completed!")
        print(f"Final success rate: {recent_success_rate:.2%}")
        print(f"Models saved to {self.models_dir}/")

    def evaluate(self, num_episodes: int = 10) -> Tuple[float, float]:
        """
        Evaluate current policy.

        Args:
            num_episodes: Number of evaluation episodes

        Returns:
            mean_reward: Average reward
            success_rate: Fraction of successful episodes
        """
        self.network_A.eval()
        self.network_B.eval()
        
        episode_rewards = []
        successes = []
        
        for _ in range(num_episodes):
            obs_A, obs_B = self.env.reset()
            episode_reward = 0.0
            
            while True:
                # Greedy actions (epsilon=0)
                action_A, comm_A = self.select_action(obs_A, self.network_A, 0.0)
                action_B, comm_B = self.select_action(obs_B, self.network_B, 0.0)
                
                (next_obs_A, next_obs_B), reward, done = self.env.step(action_A, action_B, comm_A, comm_B)
                episode_reward += reward
                
                if done:
                    pos_A = self.env.agent_positions[0]
                    pos_B = self.env.agent_positions[1]
                    success = (self.env.grid[pos_A[0], pos_A[1]] == 2 and 
                              self.env.grid[pos_B[0], pos_B[1]] == 2)
                    successes.append(success)
                    break
                
                obs_A, obs_B = next_obs_A, next_obs_B
            
            episode_rewards.append(episode_reward)
        
        self.network_A.train()
        self.network_B.train()
        
        return np.mean(episode_rewards), np.mean(successes)


def main():
    """
    Parse arguments and run training.
    """
    parser = argparse.ArgumentParser(description='Train Multi-Agent DQN')

    # Environment parameters
    parser.add_argument('--grid_size', type=int, nargs=2, default=[10, 10],
                       help='Grid dimensions')
    parser.add_argument('--max_steps', type=int, default=50,
                       help='Maximum steps per episode')

    # Training parameters
    parser.add_argument('--num_episodes', type=int, default=5000,
                       help='Number of training episodes')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')

    # Exploration parameters
    parser.add_argument('--epsilon_start', type=float, default=1.0,
                       help='Initial exploration rate')
    parser.add_argument('--epsilon_end', type=float, default=0.05,
                       help='Final exploration rate')
    parser.add_argument('--epsilon_decay', type=float, default=0.995,
                       help='Epsilon decay rate')

    # Network parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden layer size')
    parser.add_argument('--target_update', type=int, default=100,
                       help='Target network update frequency')

    # Ablation study mode
    parser.add_argument('--mode', type=str, default='full',
                       choices=['independent', 'comm', 'full'],
                       help='Information mode: independent (mask comm+dist), '
                            'comm (mask dist only), full (no masking)')

    # Other parameters
    parser.add_argument('--seed', type=int, default=641,
                       help='Random seed')
    parser.add_argument('--save_freq', type=int, default=500,
                       help='Model save frequency')

    args = parser.parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    
    # Create environment
    env = MultiAgentEnv(grid_size=tuple(args.grid_size), max_steps=args.max_steps, seed=args.seed)
    
    # Create trainer
    trainer = MultiAgentTrainer(env, args)
    
    # Run training
    trainer.train()
    
    # Final evaluation
    print("\nRunning final evaluation...")
    mean_reward, success_rate = trainer.evaluate(num_episodes=100)
    print(f"Final Evaluation - Mean Reward: {mean_reward:.2f}, Success Rate: {success_rate:.2%}")


if __name__ == '__main__':
    main()