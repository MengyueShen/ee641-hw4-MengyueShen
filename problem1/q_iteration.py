"""
Q-Iteration algorithm for solving MDPs.
"""

import numpy as np
from typing import Tuple, Optional
from environment import GridWorldEnv


class QIteration:
    """
    Q-Iteration solver for gridworld MDP.

    Computes optimal action-value function Q* using dynamic programming.
    """

    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        """
        Initialize Q-Iteration solver.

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
        Run Q-iteration until convergence.

        Args:
            max_iterations: Maximum number of iterations

        Returns:
            q_values: Converged Q-function Q(s,a)
            n_iterations: Number of iterations until convergence
            convergence_history: List of Bellman errors per iteration
        """
        q_values = np.zeros((self.n_states, self.n_actions))
        convergence_history = []
        
        for iteration in range(max_iterations):
            new_q_values = np.zeros((self.n_states, self.n_actions))
            
            for state in range(self.n_states):
                # Terminal states have Q-value 0
                if self.env.is_terminal(state):
                    new_q_values[state, :] = 0.0
                else:
                    for action in range(self.n_actions):
                        new_q_values[state, action] = self.bellman_update(state, action, q_values)
            
            # Check convergence
            max_diff = np.max(np.abs(new_q_values - q_values))
            convergence_history.append(max_diff)
            
            if max_diff < self.epsilon:
                return new_q_values, iteration + 1, convergence_history
            
            q_values = new_q_values.copy()
        
        return q_values, max_iterations, convergence_history

    def bellman_update(self, state: int, action: int, q_values: np.ndarray) -> float:
        """
        Compute updated Q-value for a state-action pair.

        Args:
            state: State index
            action: Action index
            q_values: Current Q-function

        Returns:
            Updated Q-value for (s,a)
        """
        # If terminal state, Q-value is 0
        if self.env.is_terminal(state):
            return 0.0
        
        transitions = self.env.get_transition_prob(state, action)
        updated_q = 0.0
        
        for next_state, prob in transitions.items():
            reward = self.env.get_reward(state, action, next_state)
            # If next state is terminal, future value is 0
            if self.env.is_terminal(next_state):
                max_q_next = 0.0
            else:
                max_q_next = np.max(q_values[next_state])
            updated_q += prob * (reward + self.gamma * max_q_next)
        
        return updated_q

    def extract_policy(self, q_values: np.ndarray) -> np.ndarray:
        """
        Extract optimal policy from Q-function.

        Args:
            q_values: Optimal Q-function

        Returns:
            policy: Array of optimal actions for each state
        """
        policy = np.zeros(self.n_states, dtype=np.int32)
        
        for state in range(self.n_states):
            if self.env.is_terminal(state):
                # Terminal state: policy doesn't matter, set to 0
                policy[state] = 0
            else:
                policy[state] = np.argmax(q_values[state])
        
        return policy

    def extract_values(self, q_values: np.ndarray) -> np.ndarray:
        """
        Extract value function from Q-function.

        Args:
            q_values: Q-function

        Returns:
            values: State value function V(s) = max_a Q(s,a)
        """
        values = np.zeros(self.n_states)
        
        for state in range(self.n_states):
            values[state] = np.max(q_values[state])
        
        return values

    def compute_bellman_error(self, q_values: np.ndarray) -> float:
        """
        Compute Bellman error for current Q-function.

        Args:
            q_values: Current Q-function

        Returns:
            Maximum Bellman error across all state-action pairs
        """
        max_error = 0.0
        
        for state in range(self.n_states):
            for action in range(self.n_actions):
                updated_q = self.bellman_update(state, action, q_values)
                error = abs(q_values[state, action] - updated_q)
                max_error = max(max_error, error)
        
        return max_error