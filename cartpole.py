"""
Author: TBSDrJ
Date: Spring 2025
Purpose: Trying to carry out a Reinforcement Learning in Torch.
Reference: https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
"""
import torch
import gymnasium as gym

torch.set_default_device("mps")

env = gym.make("CartPole-v1")

