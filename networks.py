"""The neural network used for every actor and critic, plus discounted returns-to-go."""

import torch
import torch.nn as nn


def make_network(n_inputs, n_outputs, hidden_size=128):
    """Same size as the Q-network of Assignment 3: two hidden layers of 128 neurons."""
    return nn.Sequential(
        nn.Linear(n_inputs, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, n_outputs),
    )


def compute_returns_to_go(rewards, next_values, terminated, finished, gamma):
    """Discounted rewards-to-go with bootstrapping at rollout/truncation boundaries.

    All inputs are 1D tensors of length T from a single-environment rollout.
    terminated = episode truly ended (no future value)
    finished   = terminated OR truncated (bootstrap on truncation, reset running return)
    """
    returns = torch.zeros_like(rewards)
    running = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
    length = len(rewards)
    for t in reversed(range(length)):
        if finished[t]:
            running = rewards[t] + gamma * (1.0 - terminated[t]) * next_values[t]
        elif t == length - 1:
            running = rewards[t] + gamma * next_values[t]
        else:
            running = rewards[t] + gamma * running
        returns[t] = running
    return returns
