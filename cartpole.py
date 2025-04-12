"""
Author: TBSDrJ
Date: Spring 2025
Purpose: Trying to carry out a Reinforcement Learning in Torch.
Reference: https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

Note: The state of the Cartpole Environment consists for 4 32-bit float values:
(Positive values = to the right, Negative = left)
1. Cart Position, -4.8 to 4.8.
2. Cart Velocity, -Inf to Inf.
3. Pole Angle, in radians, -.4189 to .4189 (24 deg).
4. Pole Angular Velocity, -Inf to Inf.
Notes:
Episode ends if Cart Position goes beyond +/-2.4 or Pole Angle goes beyond 
+/-.2094 (12 deg).
All four values start randomly chosen -0.05 to 0.05.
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
    
    def append(self, state: gym.spaces.box.Box, action: int, 
            next_state: gym.spaces.box.Box, reward: int) -> None:
        """Append a Transition to the memory."""
        self.memory.append(Transition(state, action, next_state, reward))

    def random_sample(self, batch_size: int) -> list[Transition]:
        """Get a random sample of entries from the memory."""
        return random.sample(self.memory, batch_size)

    def __len__(self) -> int:
        return len(self.memory)

class DQN(torch.nn.Module):
    def __init__(self, n_observations: int, n_actions: int):
        super().__init__()
        self.linear_0 = torch.nn.Linear(n_observations, 128)
        self.linear_1 = torch.nn.Linear(128, 128)
        self.linear_2 = torch.nn.Linear(128, n_actions)
        # This has the same effect as ReLU.  See note at the end of the code.
        self.relu = torch.nn.ELU(alpha=0)
    
    def forward(self, x) -> torch.tensor:
        """Returns one or batch of pairs of floats: (prob_left, prob_right)"""
        y = self.linear_0(x)
        y = self.relu(y)
        y = self.linear_1(y)
        y = self.relu(y)
        y = self.linear_2(y)
        return y

n_actions = env.action_space.n
state, info = env.reset()
n_observations = len(state)

policy_net = DQN(n_observations, n_actions)
target_net = DQN(n_observations, n_actions)
# Make it so both networks start with the exact same state/weights.
target_net.load_state_dict(policy_net.state_dict())






"""
On ReLU/ELU activation:
I am currently running Mac OS 13 and don't want to upgrade to OS 14 in the
middle of a school year in case disaster strikes when I upgrade.  ReLU is not
properly implemented for mps device in Torch until OS 14, so if I use ReLU in
a model, it falls back to CPU for these calculations.  I'm not sure how much
this matters on mps -- on cuda, it would be a huge impact because all the
values would have to get copied from GPU memory to RAM, operated on, then 
copied back.  With mps, the RAM is integrated, so it might not matter a lot, 
but it still might need to get moved, which would be expensive.  But ELU does
not trigger this warning, and an ELU with alpha=0 has the exact same effect
as a ReLU, so I'll go with that for now.  Computing the exp(x) in the ELU might
actually take longer than the switch to CPU for ReLU, I'll have to test that 
out later.
"""