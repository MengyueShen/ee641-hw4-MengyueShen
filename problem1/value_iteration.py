"""
Value Iteration algorithm for solving MDPs.
"""

import numpy as np
from typing import Tuple, Optional
from environment import GridWorldEnv


class ValueIteration:
    """
    Value Iteration solver for gridworld MDP.

    Computes optimal value function V* using dynamic programming.
    """

    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        """
        Initialize Value Iteration solver.

        Args:
            env: GridWorld environment
            gamma: Discount factor
            epsilon: Convergence threshold
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_states = env.grid_size ** 2
        self.n_actions = env.action_space

    def solve(self, max_iterations: int = 1000) -> Tuple[np.ndarray, int, list]:
        """
        Run value iteration until convergence.

        Args:
            max_iterations: Maximum number of iterations

        Returns:
            values: Converged value function V(s)
            n_iterations: Number of iterations until convergence
            convergence_history: List of Bellman errors per iteration
        """
        values = np.zeros(self.n_states)
        convergence_history = []
        
        for iteration in range(max_iterations):
            new_values = np.zeros(self.n_states)
            
            for state in range(self.n_states):
                new_values[state] = self.bellman_backup(state, values)
            
            # Check convergence
            max_diff = np.max(np.abs(new_values - values))
            convergence_history.append(max_diff)
            
            if max_diff < self.epsilon:
                return new_values, iteration + 1, convergence_history
            
            values = new_values.copy()
        
        return values, max_iterations, convergence_history

    def compute_q_values(self, state: int, values: np.ndarray) -> np.ndarray:
        """
        Compute Q-values for all actions in a state.

        Args:
            state: State index
            values: Current value function

        Returns:
            q_values: Array of Q(s,a) for each action
        """
        q_values = np.zeros(self.n_actions)
        
        for action in range(self.n_actions):
            transitions = self.env.get_transition_prob(state, action)
            q_value = 0.0
            for next_state, prob in transitions.items():
                reward = self.env.get_reward(state, action, next_state)
                q_value += prob * (reward + self.gamma * values[next_state])
            q_values[action] = q_value
        
        return q_values

    def extract_policy(self, values: np.ndarray) -> np.ndarray:
        """
        Extract optimal policy from value function.

        Args:
            values: Optimal value function

        Returns:
            policy: Array of optimal actions for each state
        """
        policy = np.zeros(self.n_states, dtype=np.int32)
        
        for state in range(self.n_states):
            if self.env.is_terminal(state):
                # Terminal state: policy doesn't matter, set to 0
                policy[state] = 0
            else:
                q_values = self.compute_q_values(state, values)
                policy[state] = np.argmax(q_values)
        
        return policy

    def bellman_backup(self, state: int, values: np.ndarray) -> float:
        """
        Perform Bellman backup for a single state.

        Args:
            state: State index
            values: Current value function

        Returns:
            Updated value for state
        """
        if self.env.is_terminal(state):
            return 0.0
        
        q_values = self.compute_q_values(state, values)
        return np.max(q_values)

    def compute_bellman_error(self, values: np.ndarray) -> float:
        """
        Compute Bellman error for current value function.

        Bellman error = max_s |V(s) - max_a Q(s,a)|

        Args:
            values: Current value function

        Returns:
            Maximum Bellman error across all states
        """
        max_error = 0.0
        
        for state in range(self.n_states):
            optimal_value = self.bellman_backup(state, values)
            error = abs(values[state] - optimal_value)
            max_error = max(max_error, error)
        
        return max_error