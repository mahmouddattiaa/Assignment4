"""The Gymnasium environments used in this assignment.

make_env() builds the unmodified classic-control environments so that all
observations and rewards match the standard Gymnasium tasks (including the
sparse reward of MountainCar-v0).
"""

import gymnasium as gym

ENVIRONMENTS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]


def make_env(env_name, render_mode=None):
    return gym.make(env_name, render_mode=render_mode)
