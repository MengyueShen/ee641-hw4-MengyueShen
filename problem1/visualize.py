"""
Visualization utilities for gridworld and policies.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from typing import Optional, Tuple
import os


class GridWorldVisualizer:
    """
    Visualizer for gridworld environment, value functions, and policies.
    """

    def __init__(self, grid_size: int = 5):
        """
        Initialize visualizer.

        Args:
            grid_size: Size of grid
        """
        self.grid_size = grid_size

        # Define special positions (must match environment.py)
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(2, 2), (1, 3)]
        self.penalties = [(3, 1), (0, 3)]

    def plot_value_function(self, values: np.ndarray, title: str = "Value Function") -> None:
        """
        Plot value function as heatmap.

        Args:
            values: Value function V(s) for each state
            title: Plot title
        """
        values_2d = values.reshape(self.grid_size, self.grid_size)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(values_2d, cmap='viridis', aspect='auto')
        
        # Mark special cells
        ax.text(self.start_pos[1], self.start_pos[0], 'S', ha='center', va='center',
                fontsize=14, fontweight='bold', color='white')
        ax.text(self.goal_pos[1], self.goal_pos[0], 'G', ha='center', va='center',
                fontsize=14, fontweight='bold', color='white')
        for obs in self.obstacles:
            ax.text(obs[1], obs[0], 'X', ha='center', va='center',
                    fontsize=14, fontweight='bold', color='white')
        for pen in self.penalties:
            ax.text(pen[1], pen[0], 'P', ha='center', va='center',
                    fontsize=14, fontweight='bold', color='white')
        
        # Add text annotations for values
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                text = ax.text(j, i, f'{values_2d[i, j]:.2f}',
                              ha="center", va="center", color="white", fontsize=8)
        
        ax.set_title(title, fontsize=16)
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        plt.colorbar(im, ax=ax)
        
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/value_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_policy(self, policy: np.ndarray, title: str = "Optimal Policy") -> None:
        """
        Plot policy with arrows showing optimal actions.

        Args:
            policy: Array of optimal actions for each state
            title: Plot title
        """
        # Arrow directions: UP, RIGHT, DOWN, LEFT
        arrow_dirs = {
            0: (0, -0.3),  # UP
            1: (0.3, 0),   # RIGHT
            2: (0, 0.3),   # DOWN
            3: (-0.3, 0)   # LEFT
        }
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Create grid
        for i in range(self.grid_size + 1):
            ax.axhline(i - 0.5, color='gray', linewidth=0.5)
            ax.axvline(i - 0.5, color='gray', linewidth=0.5)
        
        # Plot arrows for each state
        policy_2d = policy.reshape(self.grid_size, self.grid_size)
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                pos = (i, j)
                if pos in self.obstacles:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='black', edgecolor='gray'))
                    ax.text(j, i, 'X', ha='center', va='center',
                           fontsize=14, fontweight='bold', color='white')
                elif pos == self.goal_pos:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='green', edgecolor='gray'))
                    ax.text(j, i, 'G', ha='center', va='center',
                           fontsize=14, fontweight='bold', color='white')
                elif pos in self.penalties:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='red', edgecolor='gray'))
                    ax.text(j, i, 'P', ha='center', va='center',
                           fontsize=14, fontweight='bold', color='white')
                elif pos == self.start_pos:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='blue', edgecolor='gray', alpha=0.3))
                    dx, dy = arrow_dirs[policy_2d[i, j]]
                    ax.arrow(j, i, dx, dy, head_width=0.15, head_length=0.1,
                           fc='black', ec='black', linewidth=2)
                else:
                    dx, dy = arrow_dirs[policy_2d[i, j]]
                    ax.arrow(j, i, dx, dy, head_width=0.15, head_length=0.1,
                           fc='black', ec='black', linewidth=2)
        
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(self.grid_size - 0.5, -0.5)
        ax.set_title(title, fontsize=16)
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/policy_arrows.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_q_function(self, q_values: np.ndarray, title: str = "Q-Function") -> None:
        """
        Plot Q-function with multiple subplots for each action.

        Args:
            q_values: Q-function Q(s,a)
            title: Plot title
        """
        action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes = axes.flatten()
        
        for action in range(4):
            ax = axes[action]
            q_2d = q_values[:, action].reshape(self.grid_size, self.grid_size)
            im = ax.imshow(q_2d, cmap='viridis', aspect='auto')
            
            # Mark special cells
            ax.text(self.start_pos[1], self.start_pos[0], 'S', ha='center', va='center',
                    fontsize=10, fontweight='bold', color='white')
            ax.text(self.goal_pos[1], self.goal_pos[0], 'G', ha='center', va='center',
                    fontsize=10, fontweight='bold', color='white')
            for obs in self.obstacles:
                ax.text(obs[1], obs[0], 'X', ha='center', va='center',
                        fontsize=10, fontweight='bold', color='white')
            for pen in self.penalties:
                ax.text(pen[1], pen[0], 'P', ha='center', va='center',
                        fontsize=10, fontweight='bold', color='white')
            
            ax.set_title(f'Q(s, {action_names[action]})', fontsize=12)
            ax.set_xticks(range(self.grid_size))
            ax.set_yticks(range(self.grid_size))
            plt.colorbar(im, ax=ax)
        
        fig.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/q_functions.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_convergence(self, vi_history: list, qi_history: list) -> None:
        """
        Plot convergence curves for both algorithms.

        Args:
            vi_history: Value iteration convergence history
            qi_history: Q-iteration convergence history
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        vi_iterations = list(range(1, len(vi_history) + 1))
        qi_iterations = list(range(1, len(qi_history) + 1))
        
        ax.plot(vi_iterations, vi_history, label='Value Iteration', marker='o', markersize=4)
        ax.plot(qi_iterations, qi_history, label='Q-Iteration', marker='s', markersize=4)
        
        ax.set_yscale('log')
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Bellman Error (log scale)', fontsize=12)
        ax.set_title('Algorithm Convergence', fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/convergence.png', dpi=150, bbox_inches='tight')
        plt.close()

    def create_comparison_figure(self, vi_values: np.ndarray, qi_values: np.ndarray,
                                vi_policy: np.ndarray, qi_policy: np.ndarray) -> None:
        """
        Create comparison figure showing both algorithms' results.

        Args:
            vi_values: Value function from Value Iteration
            qi_values: Value function from Q-Iteration
            vi_policy: Policy from Value Iteration
            qi_policy: Policy from Q-Iteration
        """
        fig = plt.figure(figsize=(16, 16))
        
        # Top left: VI value function
        ax1 = plt.subplot(2, 2, 1)
        vi_2d = vi_values.reshape(self.grid_size, self.grid_size)
        im1 = ax1.imshow(vi_2d, cmap='viridis', aspect='auto')
        ax1.set_title('Value Iteration: Value Function', fontsize=14)
        ax1.set_xticks(range(self.grid_size))
        ax1.set_yticks(range(self.grid_size))
        plt.colorbar(im1, ax=ax1)
        
        # Top right: QI value function
        ax2 = plt.subplot(2, 2, 2)
        qi_2d = qi_values.reshape(self.grid_size, self.grid_size)
        im2 = ax2.imshow(qi_2d, cmap='viridis', aspect='auto')
        ax2.set_title('Q-Iteration: Value Function', fontsize=14)
        ax2.set_xticks(range(self.grid_size))
        ax2.set_yticks(range(self.grid_size))
        plt.colorbar(im2, ax=ax2)
        
        # Bottom left: VI policy
        ax3 = plt.subplot(2, 2, 3)
        self._plot_policy_on_axes(ax3, vi_policy, 'Value Iteration: Policy')
        
        # Bottom right: QI policy
        ax4 = plt.subplot(2, 2, 4)
        self._plot_policy_on_axes(ax4, qi_policy, 'Q-Iteration: Policy')
        
        plt.tight_layout()
        
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_policy_on_axes(self, ax, policy: np.ndarray, title: str) -> None:
        """Helper method to plot policy on given axes."""
        arrow_dirs = {
            0: (0, -0.3),  # UP
            1: (0.3, 0),   # RIGHT
            2: (0, 0.3),   # DOWN
            3: (-0.3, 0)   # LEFT
        }
        
        for i in range(self.grid_size + 1):
            ax.axhline(i - 0.5, color='gray', linewidth=0.5)
            ax.axvline(i - 0.5, color='gray', linewidth=0.5)
        
        policy_2d = policy.reshape(self.grid_size, self.grid_size)
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                pos = (i, j)
                if pos in self.obstacles:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='black', edgecolor='gray'))
                    ax.text(j, i, 'X', ha='center', va='center',
                           fontsize=10, fontweight='bold', color='white')
                elif pos == self.goal_pos:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='green', edgecolor='gray'))
                    ax.text(j, i, 'G', ha='center', va='center',
                           fontsize=10, fontweight='bold', color='white')
                elif pos in self.penalties:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='red', edgecolor='gray'))
                    ax.text(j, i, 'P', ha='center', va='center',
                           fontsize=10, fontweight='bold', color='white')
                elif pos == self.start_pos:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor='blue', edgecolor='gray', alpha=0.3))
                    dx, dy = arrow_dirs[policy_2d[i, j]]
                    ax.arrow(j, i, dx, dy, head_width=0.15, head_length=0.1,
                           fc='black', ec='black', linewidth=1.5)
                else:
                    dx, dy = arrow_dirs[policy_2d[i, j]]
                    ax.arrow(j, i, dx, dy, head_width=0.15, head_length=0.1,
                           fc='black', ec='black', linewidth=1.5)
        
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(self.grid_size - 0.5, -0.5)
        ax.set_title(title, fontsize=14)
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))


def visualize_results():
    """
    Load and visualize saved results from training.
    """
    # Load saved results
    vi_data = np.load('results/value_iteration.npz')
    qi_data = np.load('results/q_iteration.npz')
    
    vi_values = vi_data['values']
    vi_policy = vi_data['policy']
    vi_history = vi_data['convergence_history'].tolist()
    
    qi_values = qi_data['values']
    qi_policy = qi_data['policy']
    qi_q_values = qi_data['q_values']
    qi_history = qi_data['convergence_history'].tolist()
    
    # Create visualizer
    visualizer = GridWorldVisualizer()
    
    # Generate visualizations
    print("Generating visualizations...")
    visualizer.plot_value_function(vi_values, "Value Iteration: Value Function")
    print("  - Value function heatmap saved")
    
    visualizer.plot_policy(vi_policy, "Value Iteration: Optimal Policy")
    print("  - Policy arrows saved")
    
    visualizer.plot_q_function(qi_q_values, "Q-Iteration: Q-Function")
    print("  - Q-function heatmaps saved")
    
    visualizer.plot_convergence(vi_history, qi_history)
    print("  - Convergence plot saved")
    
    visualizer.create_comparison_figure(vi_values, qi_values, vi_policy, qi_policy)
    print("  - Comparison figure saved")
    
    # Print summary statistics
    print("\n" + "=" * 50)
    print("Summary Statistics:")
    print("=" * 50)
    print(f"Value Iteration:")
    print(f"  - Max value: {np.max(vi_values):.4f}")
    print(f"  - Min value: {np.min(vi_values):.4f}")
    print(f"  - Mean value: {np.mean(vi_values):.4f}")
    
    print(f"\nQ-Iteration:")
    print(f"  - Max value: {np.max(qi_values):.4f}")
    print(f"  - Min value: {np.min(qi_values):.4f}")
    print(f"  - Mean value: {np.mean(qi_values):.4f}")
    
    policy_match = np.array_equal(vi_policy, qi_policy)
    value_diff = np.max(np.abs(vi_values - qi_values))
    print(f"\nComparison:")
    print(f"  - Policies match: {policy_match}")
    print(f"  - Max value difference: {value_diff:.6f}")
    
    print("\nAll visualizations saved to results/visualizations/")


if __name__ == '__main__':
    visualize_results()