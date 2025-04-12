"""
Author: TBSDrJ
Date: Spring 2025
Purpose: Trying to carry out a Reinforcement Learning in Torch.
Reference: https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
"""
from collections import namedtuple, deque
import random

import torch
import gymnasium as gym

torch.set_default_device("mps")

env = gym.make("CartPole-v1")

Transition = namedtuple('Transition', 
        ('state', 'action', 'next_state', 'reward')
)

class ReplayMemory:
    def __init__(self, max_lenth: int):
        self.memory = deque([], maxlen=max_length)
    
    def append(self, state: (float, float, float, float), action: int, 
            next_state: (float, float, float, float), reward: int) -> None:
        """Append a Transition to the memory.
        
        TODO: Not sure about data type on state.  Might be tensor?"""
        self.memory.append(Transition(state, action, next_state, reward))

    def random_sample(self, batch_size: int) -> list[Transition]:
        """Get a random sample of entries from the memory."""
        return random.sample(self.memory, batch_size)

    def __len__(self) -> int:
        return len(self.memory)

class DQN(torch.nn.Module):
    def __init__(self, n_observations: int, n_actions: int):
        self.linear_0 = torch.nn.Linear(n_observations, 128)
        self.linear_1 = torch.nn.Linear(128, 128)
        self.linear_2 = torch.nn.Linear(128, n_actions)
        self.relu = torch.nn.ReLU()
    
    def forward(self, x) -> torch.tensor:
        """Returns one or batch of pairs of floats: (prob_left, prob_right)"""
        y = self.linear_0(x)
        y = self.relu(y)
        y = self.linear_1(y)
        y = self.relu(y)
        y = self.linear_2(y)
        return y

