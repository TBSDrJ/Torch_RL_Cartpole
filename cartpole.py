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
        # print("select_action() using network")
        # print(f"Return from policy_net: {policy_net(state)}")
        with torch.no_grad():
            # Original documentation has max(1), I think this is a difference
            #    due to my gymnasium library being v.1.x and theirs being 
            #    v.0.x, but that's just a guess.
            return policy_net(state).max(0).indices.view(1, 1)
    else:
        # print("select_action() using random")
        return torch.tensor([[env.action_space.sample()]], dtype=torch.int64)

def optimize_model() -> None:
    """Perform optimization for one training step.
    
    There are several details that I don't fully understand yet.
    The batching worked differently for me that what they show."""
    if len(memory) < BATCH_SIZE:
        return
    # How much to discount future rewards per step
    discount = 0.99 
    transitions = memory.random_sample(BATCH_SIZE)
    # This sets up the batches inside the Transition instead of outside --
    # Instead of having a batch of Transitions, you have a Transition, where
    #    each field is a batch of states/actions/rewards
    # This allows us to access eg all of the next_states using batch.next_state
    batch = Transition(*zip(*transitions))
    # pprint(transitions)
    # pprint(zip(*transitions))
    # pprint(batch)
    # Set up a list of True/False, showing if simulation ended on this step.
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, 
            batch.next_state)), dtype=torch.bool)
    # print(non_final_mask)
    non_final_next_states = [s for s in batch.next_state if s is not None]
    non_final_next_states = torch.cat(non_final_next_states).reshape(
                (len(non_final_next_states), 4))
    # print(non_final_next_states)
    # This next one should = BATCH_SIZE
    # print(non_final_mask.shape)
    # This next one should = ((BATCH_SIZE - n), 4), n = # of Final states
    # So, if you have BATCH_SIZE=16, and 1 False, you get [15, 4].
    # print(non_final_next_states.shape)
    state_batch = torch.cat(batch.state).reshape((BATCH_SIZE, 4))
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)
    """
    Here, they say they are calculating Q(s_t, a).  What this seems to mean: 
    Notice in the line of code below: 
        0. This is the Q from the name "Deep Q Network."
        1. The action_batch contains the chosen action, 0 or 1, one for each
        entry in the batch.
        2. The policy_net(state_batch) contains the outputs from the network
        where the action was chosen from, which means it is a length 2 tensor
        whose larger value was chosen to decide the action.
        3. The gather() call means we are choosing the value from the network
        output that was the one that gave us the action, which, if the network
        was used to decide the action, would mean that it is the max of the two.
        4. The question I have:
            a. Some (most at the beginning) of the actions were chosen randomly,
            not based on the network. So, the network output chosen might not
            mean that it is the maximum, and in fact is entirely unrelated to
            the action chosen. What does this mean for the training?
    """
    state_action_values = policy_net(state_batch).gather(1, action_batch)
    # pprint(list(zip(state_action_values, action_batch)))
    # print(state_action_values.gather(1, action_batch))
    
    # This is computing V(s_{t+1}), which is related to expected values.
    next_state_values = torch.zeros(BATCH_SIZE, dtype=torch.float32)
    with torch.no_grad():
        # By using non_final_mask, a 0.0 remains when a False is found.
        next_state_values[non_final_mask] = target_net(
                non_final_next_states).max(1).values
    # pprint(list(zip(target_net(non_final_next_states), non_final_mask)))
    # print(next_state_values)

    # These are the expected Q values from the network, which we will compare
    #   to the Q values from the actions.
    expected_state_action_values = (next_state_values * discount) + reward_batch
    # print(expected_state_action_values.shape)
    # print(expected_state_action_values.unsqueeze(1).shape)

    # unsqueeze adds a dimension here, making a tensor of shape [16] to [16,1]
    loss = torch.nn.HuberLoss()(state_action_values, 
            expected_state_action_values.unsqueeze(1))

    optimizer.zero_grad()
    loss.backward()
    # If any parameters get a gradient value more than 100 away from zero, then
    #   clip it to 100.
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

# Set up enough to be able to call optimize_model() so we can test.
start_state = torch.tensor(state)
terminated = False
i = 0
# for i in range(BATCH_SIZE):
while not terminated or i < BATCH_SIZE:
    i += 1
    action = select_action(start_state, 0)
    # As far as I can tell, both truncated and info are never used in Cartpole
    end_state, reward, terminated, truncated, info = env.step(action.item())
    end_state = torch.tensor(end_state)
    if terminated or truncated:
        start_state, info = env.reset()
        start_state = torch.tensor(start_state, dtype=torch.float32)
        end_state = None
        # The tutorial does not have reward=0 here, but I think it's better.
        reward = torch.tensor([0], dtype=torch.float32)
    else:
        start_state = end_state
        reward = torch.tensor([reward], dtype=torch.float32)
    memory.append(start_state, action, end_state, reward)
# print(memory[-1])
# print(env.step(select_action(start_state, 0).item()))
optimize_model()