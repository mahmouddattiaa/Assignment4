"""Train one agent (A2C, PPO or SAC) on one game, test it 100 times, and save everything.

    python train.py --env CartPole-v1 --algo ppo --gamma 0.99 --lr 0.001 --video

What it does:
  1. trains for --steps environment steps in a single unmodified environment and logs to Weights & Biases
  2. tests the FINAL trained agent for 100 episodes with no randomness in its actions
  3. (with --video) records one test episode with RecordVideo
  4. saves results/<name>.json and models/<name>.pt

W&B without an account: set WANDB_MODE=offline, upload later with "wandb sync wandb/offline-run-*".
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import wandb
from gymnasium.wrappers import RecordVideo

from a2c import A2CAgent
from envs import ENVIRONMENTS, make_env
from ppo import PPOAgent
from sac import SACAgent

WANDB_PROJECT = "RL-Assignment4-PolicyGradient"

# Environment step budgets per algorithm and game.
STEPS = {
    "a2c": {"CartPole-v1": 200000, "Acrobot-v1": 300000, "MountainCar-v0": 300000},
    "ppo": {"CartPole-v1": 200000, "Acrobot-v1": 300000, "MountainCar-v0": 300000},
    "sac": {"CartPole-v1": 60000, "Acrobot-v1": 60000, "MountainCar-v0": 100000},
}
ROLLOUT_STEPS = {"a2c": 32, "ppo": 1024}      # steps per update (single environment)
SAC_WARMUP = 1000                             # random steps before SAC starts learning
SAC_UPDATE_EVERY = 2                          # one SAC update every 2 steps


def read_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="CartPole-v1", choices=ENVIRONMENTS)
    parser.add_argument("--algo", default="ppo", choices=["a2c", "ppo", "sac"])
    parser.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--steps", type=int, help="total environment steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-seed", type=int, default=1000, help="seed of the first test episode")
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--video", action="store_true", help="record one test episode")
    parser.add_argument("--group", default="", help="W&B group")
    parser.add_argument("--name", default="", help="run name")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = STEPS[args.algo][args.env]
    if args.name == "":
        args.name = f"{args.env}_{args.algo}_g{args.gamma}_lr{args.lr}_s{args.seed}"
    return args


class Tracker:
    """Logs every finished episode to Weights & Biases."""

    def __init__(self):
        self.rewards = []
        self.lengths = []
        self.steps = []              # environment steps done when each episode finished
        self.start_time = time.time()

    def training_time(self):
        return time.time() - self.start_time

    def episode_finished(self, reward, length, total_steps, losses):
        self.rewards.append(reward)
        self.lengths.append(length)
        self.steps.append(total_steps)
        log = {
            "train/total_steps": total_steps,
            "train/reward": reward,
            "train/length": length,
            "train/reward_avg20": sum(self.rewards[-20:]) / len(self.rewards[-20:]),
            "train/time_s": self.training_time(),
        }
        for key in losses:
            log["train/" + key] = losses[key]
        wandb.log(log)


def train_on_policy(agent, env, args, tracker):
    """A2C and PPO: collect a single-env rollout, learn from it, discard it."""
    rollout_steps = ROLLOUT_STEPS[args.algo]
    state, info = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    episode_reward = 0.0
    episode_length = 0
    total_steps = 0
    losses = {}

    while total_steps < args.steps:
        states = []
        actions = []
        rewards = []
        next_states = []
        terminated_flags = []
        finished_flags = []

        for _ in range(rollout_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            total_steps += 1
            episode_reward += float(reward)
            episode_length += 1

            states.append(state)
            actions.append(action)
            rewards.append(float(reward))
            next_states.append(next_state)
            terminated_flags.append(float(terminated))
            finished_flags.append(float(terminated or truncated))

            if terminated or truncated:
                tracker.episode_finished(episode_reward, episode_length, total_steps, losses)
                episode_reward = 0.0
                episode_length = 0
                state, info = env.reset()
            else:
                state = next_state

        rollout = (
            torch.as_tensor(np.array(states), dtype=torch.float32),
            torch.as_tensor(np.array(actions), dtype=torch.int64),
            torch.as_tensor(np.array(rewards), dtype=torch.float32),
            torch.as_tensor(np.array(next_states), dtype=torch.float32),
            torch.as_tensor(np.array(terminated_flags), dtype=torch.float32),
            torch.as_tensor(np.array(finished_flags), dtype=torch.float32),
        )
        losses = agent.learn(rollout)
    return total_steps


def train_sac(agent, env, args, tracker):
    """SAC: store every step in the replay memory and learn from random old steps."""
    state, info = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    episode_reward = 0.0
    episode_length = 0
    losses = {}

    for step in range(1, args.steps + 1):
        if step <= SAC_WARMUP:
            action = int(env.action_space.sample())
        else:
            action = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        agent.memory.push(state, action, float(reward), next_state, float(terminated))
        state = next_state
        episode_reward += float(reward)
        episode_length += 1

        if step > SAC_WARMUP and step % SAC_UPDATE_EVERY == 0:
            losses = agent.learn()

        if terminated or truncated:
            tracker.episode_finished(episode_reward, episode_length, step, losses)
            episode_reward = 0.0
            episode_length = 0
            state, info = env.reset()
    return args.steps


def test(agent, env_name, n_episodes, first_seed):
    """Play with the most likely action every time. Returns each episode's duration and reward."""
    env = make_env(env_name)
    durations = []
    rewards = []
    for i in range(n_episodes):
        state, info = env.reset(seed=first_seed + i)
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            action = agent.select_action(state, greedy=True)
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            done = terminated or truncated
        durations.append(steps)
        rewards.append(total_reward)
    env.close()
    return durations, rewards


def record_video(agent, env_name, folder, seed):
    env = make_env(env_name, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=folder, name_prefix="test", episode_trigger=lambda e: e == 0)
    state, info = env.reset(seed=seed)
    done = False
    while not done:
        action = agent.select_action(state, greedy=True)
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    env.close()
    return os.path.join(folder, "test-episode-0.mp4")


def main():
    args = read_arguments()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)                  # lets us run several trainings at the same time

    env = make_env(args.env)
    n_inputs = env.observation_space.shape[0]
    n_actions = int(env.action_space.n)
    agent_class = {"a2c": A2CAgent, "ppo": PPOAgent, "sac": SACAgent}[args.algo]
    agent = agent_class(n_inputs, n_actions, gamma=args.gamma, lr=args.lr)

    run = wandb.init(project=WANDB_PROJECT, name=args.name, group=args.group or None, config=vars(args))
    wandb.define_metric("train/total_steps")
    wandb.define_metric("train/*", step_metric="train/total_steps")
    wandb.define_metric("test/episode")
    wandb.define_metric("test/*", step_metric="test/episode")

    # 1. Train
    tracker = Tracker()
    if args.algo == "sac":
        total_steps = train_sac(agent, env, args, tracker)
    else:
        total_steps = train_on_policy(agent, env, args, tracker)
    training_time = tracker.training_time()
    env.close()

    # 2. Test 100 episodes with the final trained weights
    durations, rewards = test(agent, args.env, args.test_episodes, args.test_seed)
    for i in range(len(durations)):
        wandb.log({"test/episode": i, "test/duration": durations[i], "test/reward": rewards[i]})
    run.summary["test/mean_duration"] = float(np.mean(durations))
    run.summary["test/std_duration"] = float(np.std(durations))
    run.summary["test/mean_reward"] = float(np.mean(rewards))
    run.summary["training_time_s"] = training_time

    # 3. Video
    if args.video:
        video_path = record_video(agent, args.env, os.path.join("videos", args.name), seed=2000)
        wandb.log({"test/video": wandb.Video(video_path, format="mp4")})

    # 4. Save
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    torch.save(agent.actor.state_dict(), os.path.join("models", args.name + ".pt"))
    results = {
        "config": vars(args),
        "history": {
            "reward": tracker.rewards,
            "length": tracker.lengths,
            "step": tracker.steps,
        },
        "training_time_s": training_time,
        "total_steps": total_steps,
        "test_durations": durations,
        "test_rewards": rewards,
    }
    with open(os.path.join("results", args.name + ".json"), "w") as f:
        json.dump(results, f)
    run.finish()
    print(f"[{args.name}] {total_steps} steps in {training_time:.0f} s, "
          f"test duration {np.mean(durations):.1f} ± {np.std(durations):.1f}")


if __name__ == "__main__":
    main()
