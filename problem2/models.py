"""
Neural network models for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class AgentDQN(nn.Module):
    """
    Deep Q-Network for agent with communication capability.

    Network processes observations and outputs both Q-values and communication signal.
    """

    def __init__(self, input_dim: int = 11, hidden_dim: int = 64, num_actions: int = 5):
        """
        Initialize DQN with dual outputs.

        Args:
            input_dim: Dimension of input observation (default 11)
            hidden_dim: Number of hidden units
            num_actions: Number of discrete actions (default 5)
        """
        super(AgentDQN, self).__init__()

        # Shared layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Action head
        self.action_head = nn.Linear(hidden_dim, num_actions)
        
        # Communication head
        self.comm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through network.

        Args:
            x: Input tensor of shape [batch_size, input_dim]

        Returns:
            action_values: Q-values for each action [batch_size, num_actions]
            comm_signal: Communication signal in [0,1] [batch_size, 1]
        """
        # Shared layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        # Action Q-values
        action_values = self.action_head(x)
        
        # Communication signal (bounded to [0,1])
        comm_signal = torch.sigmoid(self.comm_head(x))
        
        return action_values, comm_signal


class DuelingDQN(nn.Module):
    """
    Dueling DQN architecture for improved value estimation.

    Separates value and advantage streams for better learning.
    """

    def __init__(self, input_dim: int = 11, hidden_dim: int = 64, num_actions: int = 5):
        """
        Initialize Dueling DQN.

        Args:
            input_dim: Dimension of input observation (default 11)
            hidden_dim: Number of hidden units
            num_actions: Number of discrete actions
        """
        super(DuelingDQN, self).__init__()

        # Shared feature layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Value stream
        self.value_head = nn.Linear(hidden_dim, 1)
        
        # Advantage stream
        self.advantage_head = nn.Linear(hidden_dim, num_actions)
        
        # Communication head
        self.comm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with dueling architecture.

        Args:
            x: Input tensor [batch_size, input_dim]

        Returns:
            q_values: Combined Q-values [batch_size, num_actions]
            comm_signal: Communication signal in [0,1] [batch_size, 1]
        """
        # Shared features
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        # Value stream
        V = self.value_head(x)
        
        # Advantage stream
        A = self.advantage_head(x)
        
        # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = V + (A - A.mean(dim=1, keepdim=True))
        
        # Communication signal
        comm_signal = torch.sigmoid(self.comm_head(x))
        
        return q_values, comm_signal