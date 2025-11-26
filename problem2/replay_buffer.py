"""
Experience replay buffer for multi-agent DQN training.
"""

import numpy as np
import random
from typing import Tuple, List, Optional
from collections import deque


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.

    Stores joint experiences from both agents for coordinated learning.
    """

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
             action_A: int, action_B: int,
             comm_A: float, comm_B: float,
             reward: float,
             next_state_A: np.ndarray, next_state_B: np.ndarray,
             done: bool) -> None:
        """
        Store a transition in the buffer.

        Args:
            state_A: Agent A's observation
            state_B: Agent B's observation
            action_A: Agent A's action
            action_B: Agent B's action
            comm_A: Communication from A to B
            comm_B: Communication from B to A
            reward: Shared reward
            next_state_A: Agent A's next observation
            next_state_B: Agent B's next observation
            done: Whether episode terminated
        """
        transition = (state_A, state_B, action_A, action_B, comm_A, comm_B,
                     reward, next_state_A, next_state_B, done)
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Batch of transitions as separate arrays for each component
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        
        state_A_batch = np.array([e[0] for e in batch])
        state_B_batch = np.array([e[1] for e in batch])
        action_A_batch = np.array([e[2] for e in batch])
        action_B_batch = np.array([e[3] for e in batch])
        comm_A_batch = np.array([e[4] for e in batch])
        comm_B_batch = np.array([e[5] for e in batch])
        reward_batch = np.array([e[6] for e in batch])
        next_state_A_batch = np.array([e[7] for e in batch])
        next_state_B_batch = np.array([e[8] for e in batch])
        done_batch = np.array([e[9] for e in batch])
        
        return (state_A_batch, state_B_batch, action_A_batch, action_B_batch,
                comm_A_batch, comm_B_batch, reward_batch,
                next_state_A_batch, next_state_B_batch, done_batch)

    def __len__(self) -> int:
        """
        Get current size of buffer.

        Returns:
            Number of transitions in buffer
        """
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay for importance sampling.

    Samples transitions based on TD-error magnitude.
    """

    def __init__(self, capacity: int = 10000, alpha: float = 0.6,
                 beta_start: float = 0.4, beta_steps: int = 100000,
                 seed: Optional[int] = None):
        """
        Initialize prioritized replay buffer.

        Args:
            capacity: Maximum number of transitions
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_steps: Steps to anneal beta to 1.0
            seed: Random seed
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.frame = 1
        
        self.buffer = []
        self.priorities = np.zeros(capacity)
        self.max_priority = 1.0
        self.pos = 0
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def __len__(self) -> int:
        """
        Get current size of buffer.

        Returns:
            Number of transitions in buffer
        """
        return len(self.buffer)

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
             action_A: int, action_B: int,
             comm_A: float, comm_B: float,
             reward: float,
             next_state_A: np.ndarray, next_state_B: np.ndarray,
             done: bool) -> None:
        """
        Store transition with maximum priority.

        New transitions get maximum priority to ensure they're sampled at least once.
        """
        transition = (state_A, state_B, action_A, action_B, comm_A, comm_B,
                     reward, next_state_A, next_state_B, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        
        self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample batch with prioritization.

        Returns:
            transitions: Batch of transitions
            weights: Importance sampling weights
            indices: Indices for updating priorities
        """
        # Update beta
        self.beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * self.frame / self.beta_steps)
        self.frame += 1
        
        if len(self.buffer) == 0:
            return None
        
        # Sample based on priorities
        priorities = self.priorities[:len(self.buffer)]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), size=min(batch_size, len(self.buffer)), 
                                  replace=False, p=probs)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        # Get transitions
        batch = [self.buffer[idx] for idx in indices]
        
        state_A_batch = np.array([e[0] for e in batch])
        state_B_batch = np.array([e[1] for e in batch])
        action_A_batch = np.array([e[2] for e in batch])
        action_B_batch = np.array([e[3] for e in batch])
        comm_A_batch = np.array([e[4] for e in batch])
        comm_B_batch = np.array([e[5] for e in batch])
        reward_batch = np.array([e[6] for e in batch])
        next_state_A_batch = np.array([e[7] for e in batch])
        next_state_B_batch = np.array([e[8] for e in batch])
        done_batch = np.array([e[9] for e in batch])
        
        return ((state_A_batch, state_B_batch, action_A_batch, action_B_batch,
                comm_A_batch, comm_B_batch, reward_batch,
                next_state_A_batch, next_state_B_batch, done_batch),
                weights, indices)

    def update_priorities(self, indices: List[int], priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.

        Args:
            indices: Indices of transitions to update
            priorities: New priority values (typically TD-errors)
        """
        priorities = np.abs(priorities) + 1e-6  # Avoid zero priorities
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority ** self.alpha
            self.max_priority = max(self.max_priority, self.priorities[idx])