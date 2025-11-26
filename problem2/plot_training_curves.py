"""
Generate training curves for all three configurations.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import List, Tuple


def load_training_history(mode: str) -> Tuple[List[float], List[float]]:
    """
    Load training history from JSON file.
    
    Args:
        mode: Configuration mode ('independent', 'comm', 'full')
    
    Returns:
        episode_rewards: List of episode rewards
        success_rates: List of success rates (computed from episode rewards)
    """
    json_path = f'results/{mode}/training_logs/training_history.json'
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    episode_rewards = data['episode_rewards']
    success_rates = data['success_rates']
    
    return episode_rewards, success_rates


def compute_moving_average(data: List[float], window: int = 100) -> List[float]:
    """
    Compute moving average of data.
    
    Args:
        data: List of values
        window: Window size for moving average
    
    Returns:
        Moving average values
    """
    if len(data) < window:
        return data
    
    moving_avg = []
    for i in range(len(data)):
        start_idx = max(0, i - window + 1)
        moving_avg.append(np.mean(data[start_idx:i+1]))
    
    return moving_avg


def plot_training_curves():
    """
    Generate training curves for all three configurations.
    """
    modes = ['independent', 'comm', 'full']
    mode_labels = {
        'independent': 'Independent (Mask Comm+Dist)',
        'comm': 'Communication Only (Mask Dist)',
        'full': 'Full Information (No Masking)'
    }
    
    # Load data for all modes
    all_rewards = {}
    all_success_rates = {}
    
    for mode in modes:
        rewards, success_rates = load_training_history(mode)
        all_rewards[mode] = rewards
        all_success_rates[mode] = success_rates
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot average reward
    colors = {'independent': 'blue', 'comm': 'orange', 'full': 'green'}
    
    for mode in modes:
        rewards = all_rewards[mode]
        episodes = list(range(1, len(rewards) + 1))
        
        # Compute moving average
        moving_avg_rewards = compute_moving_average(rewards, window=100)
        
        # Plot raw data (light) and moving average (bold)
        ax1.plot(episodes, rewards, alpha=0.1, color=colors[mode], linewidth=0.5)
        ax1.plot(episodes, moving_avg_rewards, label=mode_labels[mode], 
                color=colors[mode], linewidth=2)
    
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Episode Reward', fontsize=12)
    ax1.set_title('Training Curves: Average Reward', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, len(all_rewards['independent']))
    
    # Plot success rate
    for mode in modes:
        success_rates = all_success_rates[mode]
        episodes = list(range(1, len(success_rates) + 1))
        
        # Compute moving average
        moving_avg_success = compute_moving_average(success_rates, window=100)
        
        # Convert to percentage
        moving_avg_success_pct = [s * 100 for s in moving_avg_success]
        
        # Plot raw data (light) and moving average (bold)
        ax2.plot(episodes, [s * 100 for s in success_rates], alpha=0.1, 
                color=colors[mode], linewidth=0.5)
        ax2.plot(episodes, moving_avg_success_pct, label=mode_labels[mode],
                color=colors[mode], linewidth=2)
    
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Success Rate (%)', fontsize=12)
    ax2.set_title('Training Curves: Success Rate', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, len(all_success_rates['independent']))
    ax2.set_ylim(0, max([max(compute_moving_average(all_success_rates[mode], 100)) * 100 
                          for mode in modes]) * 1.1)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
    print("Training curves saved to results/training_curves.png")
    
    # Also save individual plots
    for mode in modes:
        os.makedirs(f'results/{mode}/evaluation_results', exist_ok=True)
    
    plt.close()
    
    # Create individual comparison figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for idx, mode in enumerate(modes):
        rewards = all_rewards[mode]
        success_rates = all_success_rates[mode]
        episodes = list(range(1, len(rewards) + 1))
        
        # Reward plot
        moving_avg_rewards = compute_moving_average(rewards, window=100)
        axes[0, idx].plot(episodes, rewards, alpha=0.1, color=colors[mode], linewidth=0.5)
        axes[0, idx].plot(episodes, moving_avg_rewards, color=colors[mode], linewidth=2)
        axes[0, idx].set_title(f'{mode_labels[mode]}\nAverage Reward', fontsize=11)
        axes[0, idx].set_xlabel('Episode')
        axes[0, idx].set_ylabel('Reward')
        axes[0, idx].grid(True, alpha=0.3)
        
        # Success rate plot
        moving_avg_success = compute_moving_average(success_rates, window=100)
        moving_avg_success_pct = [s * 100 for s in moving_avg_success]
        axes[1, idx].plot(episodes, [s * 100 for s in success_rates], alpha=0.1,
                          color=colors[mode], linewidth=0.5)
        axes[1, idx].plot(episodes, moving_avg_success_pct, color=colors[mode], linewidth=2)
        axes[1, idx].set_title(f'{mode_labels[mode]}\nSuccess Rate', fontsize=11)
        axes[1, idx].set_xlabel('Episode')
        axes[1, idx].set_ylabel('Success Rate (%)')
        axes[1, idx].grid(True, alpha=0.3)
        axes[1, idx].set_ylim(0, max(moving_avg_success_pct) * 1.1 if max(moving_avg_success_pct) > 0 else 20)
    
    plt.suptitle('Training Curves Comparison: All Configurations', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/training_curves_comparison.png', dpi=300, bbox_inches='tight')
    print("Training curves comparison saved to results/training_curves_comparison.png")
    plt.close()


if __name__ == '__main__':
    plot_training_curves()

