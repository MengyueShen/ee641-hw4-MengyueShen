"""
Stochastic gridworld environment for reinforcement learning.
"""

import numpy as np
from typing import Tuple, List, Optional, Dict


class GridWorldEnv:
    """
    5x5 Stochastic GridWorld Environment.

    The agent navigates a grid with stochastic transitions:
    - 0.8 probability of moving in the intended direction
    - 0.1 probability of drifting left (perpendicular)
    - 0.1 probability of drifting right (perpendicular)

    Grid layout:
    - Start: (0, 0)
    - Goal: (4, 4)
    - Obstacles: (2, 2), (1, 3)
    - Penalties: (3, 1), (0, 3)
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize gridworld environment.

        Args:
            seed: Random seed for reproducibility
        """
        self.grid_size = 5
        self.max_steps = 50

        # Define special cells
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(2, 2), (1, 3)]
        self.penalties = [(3, 1), (0, 3)]
  

        # Rewards
        self.goal_reward = 10.0
        self.penalty_reward = -5.0
        self.step_cost = -0.1

        # Transition probabilities
        self.prob_intended = 0.8
        self.prob_drift = 0.1

        # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        self.action_space = 4
        self.action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']

        if seed is not None:
            np.random.seed(seed)

        self.reset()

    def reset(self) -> int:
        """
        Reset environment to initial state.

        Returns:
            state: Initial state index
        """
        self.current_pos = self.start_pos
        self.step_count = 0
        self.done = False
        return self._pos_to_state(self.current_pos)

    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        """
        Execute action in environment.

        Args:
            action: Action index (0-3)

        Returns:
            next_state: Next state index
            reward: Reward received
            done: Whether episode terminated
            info: Additional information
        """
        if self.done:
            return self._pos_to_state(self.current_pos), 0.0, True, {}
        
        # Get transition probabilities
        transitions = self.get_transition_prob(self._pos_to_state(self.current_pos), action)
        
        # Sample next state based on probabilities
        next_states = list(transitions.keys())
        probs = list(transitions.values())
        next_state = np.random.choice(next_states, p=probs)
        
        # Get reward
        reward = self.get_reward(self._pos_to_state(self.current_pos), action, next_state)
        
        # Update position
        self.current_pos = self._state_to_pos(next_state)
        self.step_count += 1
        
        # Check termination
        done = False
        if self.is_terminal(next_state):
            done = True
        elif self.step_count >= self.max_steps:
            done = True
        
        self.done = done
        
        info = {'step': self.step_count}
        return next_state, reward, done, info

    def get_transition_prob(self, state: int, action: int) -> Dict[int, float]:
        """
        Get transition probabilities P(s'|s,a).

        Args:
            state: Current state index
            action: Action index

        Returns:
            Dictionary mapping next_state -> probability
        """
        pos = self._state_to_pos(state)
        next_positions = self._get_next_positions(pos, action)
        
        transitions = {}
        for next_pos, prob in next_positions:
            next_state = self._pos_to_state(next_pos)
            if next_state in transitions:
                transitions[next_state] += prob
            else:
                transitions[next_state] = prob
        
        return transitions

    def get_reward(self, state: int, action: int, next_state: int) -> float:
        """
        Get reward for transition.

        Args:
            state: Current state index
            action: Action taken
            next_state: Resulting state

        Returns:
            Reward value
        """
        next_pos = self._state_to_pos(next_state)
        return self._calculate_reward(next_pos)

    def is_terminal(self, state: int) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State index

        Returns:
            True if terminal state
        """
        pos = self._state_to_pos(state)
        return pos == self.goal_pos

    def _pos_to_state(self, pos: Tuple[int, int]) -> int:
        """
        Convert grid position to state index.

        Args:
            pos: (row, col) position

        Returns:
            State index (0-24)
        """
        row, col = pos
        return row * self.grid_size + col

    def _state_to_pos(self, state: int) -> Tuple[int, int]:
        """
        Convert state index to grid position.

        Args:
            state: State index

        Returns:
            (row, col) position
        """
        row = state // self.grid_size
        col = state % self.grid_size
        return (row, col)

    def _is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        row, col = pos
        if row < 0 or row >= self.grid_size or col < 0 or col >= self.grid_size:
            return False
        if pos in self.obstacles:
            return False
        return True

    def _get_next_positions(self, pos: Tuple[int, int], action: int) -> List[Tuple[Tuple[int, int], float]]:
        """
        Get possible next positions and probabilities for stochastic transition.

        Args:
            pos: Current position
            action: Action to take

        Returns:
            List of (next_position, probability) tuples
        """
        row, col = pos
        
        # Action deltas: UP, RIGHT, DOWN, LEFT
        action_deltas = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        
        # Get intended direction
        intended_delta = action_deltas[action]
        
        # Get perpendicular directions (drift left and right)
        # For UP (0): left is LEFT (3), right is RIGHT (1)
        # For RIGHT (1): left is UP (0), right is DOWN (2)
        # For DOWN (2): left is RIGHT (1), right is LEFT (3)
        # For LEFT (3): left is DOWN (2), right is UP (0)
        drift_map = {
            0: (3, 1),  # UP -> LEFT, RIGHT
            1: (0, 2),  # RIGHT -> UP, DOWN
            2: (1, 3),  # DOWN -> RIGHT, LEFT
            3: (2, 0)   # LEFT -> DOWN, UP
        }
        drift_left_action, drift_right_action = drift_map[action]
        drift_left_delta = action_deltas[drift_left_action]
        drift_right_delta = action_deltas[drift_right_action]
        
        # Calculate next positions
        next_positions = []
        
        # Intended direction
        intended_pos = (row + intended_delta[0], col + intended_delta[1])
        if not self._is_valid_pos(intended_pos):
            intended_pos = pos
        next_positions.append((intended_pos, self.prob_intended))
        
        # Drift left
        drift_left_pos = (row + drift_left_delta[0], col + drift_left_delta[1])
        if not self._is_valid_pos(drift_left_pos):
            drift_left_pos = pos
        next_positions.append((drift_left_pos, self.prob_drift))
        
        # Drift right
        drift_right_pos = (row + drift_right_delta[0], col + drift_right_delta[1])
        if not self._is_valid_pos(drift_right_pos):
            drift_right_pos = pos
        next_positions.append((drift_right_pos, self.prob_drift))
        
        # Merge probabilities for same positions
        merged = {}
        for next_pos, prob in next_positions:
            if next_pos in merged:
                merged[next_pos] += prob
            else:
                merged[next_pos] = prob
        
        return list(merged.items())

    def _calculate_reward(self, pos: Tuple[int, int]) -> float:
        """
        Calculate reward for entering a position.

        Args:
            pos: Position entered

        Returns:
            Reward value
        """
        if pos == self.goal_pos:
            return self.goal_reward
        if pos in self.penalties:
            return self.penalty_reward
        return self.step_cost

    def render(self, value_function: Optional[np.ndarray] = None) -> None:
        """
        Render current state of environment.

        Args:
            value_function: Optional value function to display
        """
        # Simple text rendering
        grid = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        
        # Mark special cells
        grid[self.goal_pos[0]][self.goal_pos[1]] = 'G'
        for obs in self.obstacles:
            grid[obs[0]][obs[1]] = 'X'
        for pen in self.penalties:
            grid[pen[0]][pen[1]] = 'P'
        grid[self.current_pos[0]][self.current_pos[1]] = 'A'
        
        print("\nGrid World:")
        for row in grid:
            print(' '.join(row))
        
        if value_function is not None:
            print("\nValue Function:")
            values_2d = value_function.reshape(self.grid_size, self.grid_size)
            for row in values_2d:
                print(' '.join(f'{v:6.2f}' for v in row))