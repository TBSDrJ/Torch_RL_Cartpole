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
from pprint import pprint

import torch
import gymnasium as gym
import numpy as np

torch.set_default_device("mps")
torch.manual_seed(37)

env = gym.make("CartPole-v1")

Transition = namedtuple('Transition', 
        ('state', 'action', 'next_state', 'reward')
)

BATCH_SIZE = 16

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

    def __getitem__(self, i: int) -> Transition:
        return self.memory[i]

class DQN(torch.nn.Module):
    def __init__(self, n_observations: int, n_actions: int):
        super().__init__()
        self.linear_0 = torch.nn.Linear(n_observations, 128)
        self.linear_1 = torch.nn.Linear(128, 128)
        self.linear_2 = torch.nn.Linear(128, n_actions)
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
target_net.load_state_dict(policy_net.state_dict())

optimizer = torch.optim.AdamW(policy_net.parameters(), lr = 0.0001,
        amsgrad=True)
memory = ReplayMemory(10000)

def select_action(state: gym.spaces.box.Box, steps: int) -> torch.int64:
    """Return an action."""
    prob = random.random()
    start_thresh = 0.9
    end_thresh = 0.05
    decay_steps = 1000
    threshold = end_thresh + (start_thresh - end_thresh) * (math.exp(
            -1. * steps / decay_steps))
    if prob > threshold:
        with torch.no_grad():
            return policy_net(state).max(1).indices.view(1, 1)
    else:
        return torch.tensor([[env.action_space.sample()]], dtype=torch.int64)

def optimize_model() -> None:
    """Perform optimization for one training step."""
    if len(memory) < BATCH_SIZE:
        return
    discount = 0.99 
    transitions = memory.random_sample(BATCH_SIZE)
    batch = Transition(*zip(*transitions))
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, 
            batch.next_state)), dtype=torch.bool)
    non_final_next_states = [s for s in batch.next_state if s is not None]
    if not non_final_next_states:
        return
    non_final_next_states = torch.cat(non_final_next_states).reshape(
                (len(non_final_next_states), 4))
    state_batch = torch.cat(batch.state).reshape((BATCH_SIZE, 4))
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)
    state_action_values = policy_net(state_batch).gather(1, action_batch)
    next_state_values = torch.zeros(BATCH_SIZE, dtype=torch.float32)
    with torch.no_grad():
        next_state_values[non_final_mask] = target_net(
                non_final_next_states).max(1).values
    expected_state_action_values = (next_state_values * discount) + reward_batch
    loss = torch.nn.HuberLoss()(state_action_values, 
            expected_state_action_values.unsqueeze(1))
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()
    if float(loss):
        return float(loss)
    else:
        return 0

losses = []
episode_durations = []
for i in range(600):
    print(f"{i}", end="\r")
    state, info = env.reset()
    state = torch.tensor([state], dtype=torch.float32)
    steps = 0
    terminated = truncated = False
    ep_losses = []
    while not terminated and not truncated:
        action = select_action(state, steps + sum(episode_durations))
        next_state, reward, terminated, truncated, info = env.step(
                action.item())
        if terminated or truncated:
            next_state = None
            reward = torch.tensor([0.], dtype=torch.float32)
        else:
            next_state = torch.tensor([next_state], dtype=torch.float32)
            reward = torch.tensor([1.], dtype=torch.float32)
        steps += 1
        memory.append(state, action, next_state, reward)
        state = next_state
        ep_losses.append(optimize_model())
        # Here they do a 'soft update' of target_net -- they take only 0.5% 
        #   of the new policy_net weights, and keep 99.5% of the existing 
        #   target_net.
        target_state_dict = target_net.state_dict()
        policy_state_dict = policy_net.state_dict()
        for key in policy_state_dict:
            target_state_dict[key] = (policy_state_dict[key] * 0.005 + 
                    target_state_dict[key] * 0.995)
        target_net.load_state_dict(target_state_dict)
    if None not in ep_losses:
        losses.append(sum(ep_losses)/len(ep_losses))
    episode_durations.append(steps)
print(episode_durations)
print(losses)