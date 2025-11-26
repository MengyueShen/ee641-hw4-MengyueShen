"""
Multi-agent gridworld environment with partial observations and communication.
"""

import numpy as np
from typing import Tuple, Optional, List


class MultiAgentEnv:
    """
    Two-agent cooperative gridworld with partial observations.

    Agents must coordinate to simultaneously reach a target cell.
    Each agent observes a 3x3 local patch and exchanges communication signals.
    """

    def __init__(self, grid_size: Tuple[int, int] = (10, 10), obs_window: int = 3,
                 max_steps: int = 50, seed: Optional[int] = None):
        """
        Initialize multi-agent environment.

        Args:
            grid_size: Tuple defining grid dimensions (default 10x10)
            obs_window: Size of local observation window (must be odd, default 3)
            max_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        self.grid_size = grid_size
        self.obs_window = obs_window
        self.max_steps = max_steps

        if seed is not None:
            np.random.seed(seed)

        # Initialize grid components
        self._initialize_grid()

        # Agent state
        self.agent_positions = [None, None]
        self.comm_signals = [0.0, 0.0]
        self.step_count = 0

    def _initialize_grid(self) -> None:
        """
        Create grid with obstacles and target.

        Grid values:
        - 0: Free cell
        - 1: Obstacle
        - 2: Target
        """
        self.grid = np.zeros(self.grid_size, dtype=np.int32)
        
        # Place obstacles (up to 6, avoiding corners)
        num_obstacles = np.random.randint(0, 7)
        corners = [(0, 0), (0, self.grid_size[1]-1), 
                   (self.grid_size[0]-1, 0), (self.grid_size[0]-1, self.grid_size[1]-1)]
        
        obstacles_placed = 0
        attempts = 0
        while obstacles_placed < num_obstacles and attempts < 100:
            row = np.random.randint(0, self.grid_size[0])
            col = np.random.randint(0, self.grid_size[1])
            if (row, col) not in corners and self.grid[row, col] == 0:
                self.grid[row, col] = 1
                obstacles_placed += 1
            attempts += 1
        
        # Place target (exactly 1, avoiding obstacles and corners)
        target_placed = False
        attempts = 0
        while not target_placed and attempts < 100:
            row = np.random.randint(0, self.grid_size[0])
            col = np.random.randint(0, self.grid_size[1])
            if (row, col) not in corners and self.grid[row, col] == 0:
                self.grid[row, col] = 2
                target_placed = True
            attempts += 1

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reset environment to initial state.

        Returns:
            obs_A: Observation for Agent A (11-dimensional vector)
            obs_B: Observation for Agent B (11-dimensional vector)

        Observation format:
        - Elements 0-8: Flattened 3x3 grid patch (row-major order)
        - Element 9: Communication signal from other agent
        - Element 10: Normalized L2 distance between agents
        """
        self.step_count = 0
        self.comm_signals = [0.0, 0.0]
        
        # Find free cells
        free_cells = self._find_free_cells()
        
        # Randomly place agents on free cells
        if len(free_cells) < 2:
            raise ValueError("Not enough free cells for two agents")
        
        selected = np.random.choice(len(free_cells), size=2, replace=False)
        self.agent_positions = [free_cells[selected[0]], free_cells[selected[1]]]
        
        # Generate observations (already includes distance in _get_observation)
        obs_A = self._get_observation(0)
        obs_B = self._get_observation(1)
        
        return obs_A, obs_B

    def step(self, action_A: int, action_B: int, comm_A: float, comm_B: float) -> \
            Tuple[Tuple[np.ndarray, np.ndarray], float, bool]:
        """
        Execute one environment step.

        Args:
            action_A: Agent A's movement action (0:Up, 1:Down, 2:Left, 3:Right, 4:Stay)
            action_B: Agent B's movement action
            comm_A: Communication signal from Agent A to B
            comm_B: Communication signal from Agent B to A

        Returns:
            observations: Tuple of (obs_A, obs_B), each 11-dimensional
            reward: +10 if both agents at target, +2 if one agent at target, -0.1 per step
            done: True if both agents at target or max steps reached
        """
        # Update agent positions
        self.agent_positions[0] = self._apply_action(self.agent_positions[0], action_A)
        self.agent_positions[1] = self._apply_action(self.agent_positions[1], action_B)
        
        # Store communication signals
        self.comm_signals = [comm_A, comm_B]
        
        # Check if agents are at target
        pos_A = self.agent_positions[0]
        pos_B = self.agent_positions[1]
        at_target_A = self.grid[pos_A[0], pos_A[1]] == 2
        at_target_B = self.grid[pos_B[0], pos_B[1]] == 2
        
        # Calculate reward
        if at_target_A and at_target_B:
            reward = 10.0
            done = True
        elif at_target_A or at_target_B:
            reward = 2.0
            done = False
        else:
            reward = -0.1
            done = False
        
        # Update step count
        self.step_count += 1
        if self.step_count >= self.max_steps:
            done = True
        
        # Generate observations (already includes distance in _get_observation)
        obs_A = self._get_observation(0)
        obs_B = self._get_observation(1)
        
        return (obs_A, obs_B), reward, done

    def _get_observation(self, agent_idx: int) -> np.ndarray:
        """
        Extract local observation for an agent.

        Args:
            agent_idx: Agent index (0 for A, 1 for B)

        Returns:
            observation: 11-dimensional vector (10 from base + 1 distance)
        """
        pos = self.agent_positions[agent_idx]
        row, col = pos
        
        # Extract 3x3 patch
        patch = np.full((self.obs_window, self.obs_window), -1, dtype=np.float32)
        half_window = self.obs_window // 2
        
        for i in range(self.obs_window):
            for j in range(self.obs_window):
                patch_row = row + i - half_window
                patch_col = col + j - half_window
                if 0 <= patch_row < self.grid_size[0] and 0 <= patch_col < self.grid_size[1]:
                    patch[i, j] = float(self.grid[patch_row, patch_col])
        
        # Flatten patch
        obs = patch.flatten().astype(np.float32)
        
        # Append communication signal from other agent
        other_idx = 1 - agent_idx
        obs = np.append(obs, np.float32(self.comm_signals[other_idx]))
        
        # Append normalized distance between agents
        pos_A = self.agent_positions[0]
        pos_B = self.agent_positions[1]
        dist = np.sqrt((pos_A[0] - pos_B[0])**2 + (pos_A[1] - pos_B[1])**2)
        max_dist = np.sqrt(self.grid_size[0]**2 + self.grid_size[1]**2)
        normalized_dist = np.float32(dist / max_dist if max_dist > 0 else 0.0)
        obs = np.append(obs, normalized_dist)
        
        return obs

    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        row, col = pos
        if row < 0 or row >= self.grid_size[0] or col < 0 or col >= self.grid_size[1]:
            return False
        if self.grid[row, col] == 1:  # Obstacle
            return False
        return True

    def _apply_action(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """
        Apply movement action to position.

        Args:
            pos: Current position (row, col)
            action: Movement action (0-4)

        Returns:
            new_pos: Updated position (stays same if invalid)
        """
        row, col = pos
        
        # Map action to delta
        action_deltas = {
            0: (-1, 0),   # Up
            1: (1, 0),    # Down
            2: (0, -1),   # Left
            3: (0, 1),    # Right
            4: (0, 0)     # Stay
        }
        
        delta_row, delta_col = action_deltas[action]
        new_pos = (row + delta_row, col + delta_col)
        
        if self._is_valid_position(new_pos):
            return new_pos
        else:
            return pos

    def _find_free_cells(self) -> List[Tuple[int, int]]:
        """
        Find all free cells in the grid.

        Returns:
            List of (row, col) positions that are free
        """
        free_cells = []
        for row in range(self.grid_size[0]):
            for col in range(self.grid_size[1]):
                if self.grid[row, col] == 0:  # Free cell
                    free_cells.append((row, col))
        return free_cells

    def render(self) -> None:
        """
        Render current environment state.
        """
        print("\n" + "=" * (self.grid_size[1] * 3 + 1))
        for row in range(self.grid_size[0]):
            line = "|"
            for col in range(self.grid_size[1]):
                pos = (row, col)
                if pos == self.agent_positions[0]:
                    line += " A|"
                elif pos == self.agent_positions[1]:
                    line += " B|"
                elif self.grid[row, col] == 2:
                    line += " T|"
                elif self.grid[row, col] == 1:
                    line += " X|"
                else:
                    line += " .|"
            print(line)
        print("=" * (self.grid_size[1] * 3 + 1))
        print(f"Communication: A->B: {self.comm_signals[0]:.3f}, B->A: {self.comm_signals[1]:.3f}")
        print(f"Step: {self.step_count}/{self.max_steps}\n")