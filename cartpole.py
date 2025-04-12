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
import math

import torch
import gymnasium as gym
import numpy as np

torch.set_default_device("mps")

env = gym.make("CartPole-v1")

Transition = namedtuple('Transition', 
        ('state', 'action', 'next_state', 'reward')
)

class ReplayMemory:
    def __init__(self, max_length: int):
        self.memory = deque([], maxlen=max_length)
    
    def append(self, state: gym.spaces.box.Box, action: torch.int64, 
            next_state: gym.spaces.box.Box, reward: torch.int64) -> None:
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
        # Ended up getting the same warning on ELU that I got on ReLU.
        self.relu = torch.nn.ReLU()
    
    def forward(self, x) -> torch.tensor:
        """Returns one or batch of pairs of floats: (prob_left, prob_right)"""
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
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

# This is similar to Adam, but with a couple of variations.  Not sure how
#    much different it will turn out to be in terms of effectiveness.
optimizer = torch.optim.AdamW(policy_net.parameters(), lr = 0.0001,
        amsgrad=True)
memory = ReplayMemory(10000)

def select_action(state: gym.spaces.box.Box, steps: int) -> torch.int64:
    """Return an action.
    
    Some actions are chosen randomly, some predicted by the model.  Earlier
    in the process, choose randomly more often, following an exponential
    decay in the likelihood of whether to choose randomly or from model."""
    prob = random.random()
    start_thresh = 0.9
    end_thresh = 0.05
    decay_steps = 1000
    threshold = end_thresh + (start_thresh - end_thresh) * (math.exp(
            -1. * steps / decay_steps))
    if prob > threshold:
        print("network")
        print(policy_net(state))
        with torch.no_grad():
            # Original documentation has max(1), I think this is a difference
            #    due to my gymnasium library being v.1.x and theirs being 
            #    v.0.x, but that's just a guess.
            return policy_net(state).max(0).indices.view(1, 1)
    else:
        print("random")
        return torch.tensor([[env.action_space.sample()]], dtype=torch.int64)

