"""Hyperparameter tuning by grid search, then the final training runs.

    python tune.py              # everything (243 runs)
    python tune.py --jobs 3     # fewer runs at the same time

Finished runs (those with a results/<name>.json file) are skipped, so you can stop and restart.

Stage 1, grid search : every combination of discount factor x learning rate,
                       for every algorithm and game, with 2 seeds                 (216 runs)
Stage 2, final runs  : the best combination of each algorithm and game is trained again from
                       scratch with 3 NEW seeds, tested, and recorded on video     (27 runs)

The grid is scored on test games 3000-3099. The final runs are tested on games 1000-1099 (the same
ones as Assignment 3), so the settings were not chosen on the games we report.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from envs import ENVIRONMENTS

ALGORITHMS = ["sac", "ppo", "a2c"]
GAMMAS = [0.5, 0.7, 0.9, 0.99]          # 0.5, 0.7, 0.9 from the assignment; 0.99 was best in Assignment 3
LEARNING_RATES = [1e-3, 1e-4, 1e-5]
GRID_SEEDS = [0, 1]
FINAL_SEEDS = [10, 11, 12]


def short(env):
    return env.split("-")[0].lower()


def grid_name(env, algo, gamma, lr, seed):
    return f"grid_{short(env)}_{algo}_g{gamma}_lr{lr}_s{seed}"


def run_one(name, arguments):
    if os.path.exists(f"results/{name}.json"):
        return f"skip {name}"
    command = [sys.executable, "train.py", "--name", name] + arguments
    finished = subprocess.run(command, capture_output=True, text=True)
    if finished.returncode != 0:
        return f"FAIL {name}\n{finished.stderr[-2000:]}"
    return "done " + [line for line in finished.stdout.split("\n") if line.startswith("[")][-1]


def run_all(runs, jobs):
    print(f"{len(runs)} runs, {jobs} at a time", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_one, name, arguments) for name, arguments in runs]
        for i, future in enumerate(futures):
            print(f"[{i + 1}/{len(runs)}] {future.result()}", flush=True)


def grid_runs():
    runs = []
    for seed in GRID_SEEDS:
        for algo in ALGORITHMS:
            for env in ENVIRONMENTS:
                for gamma in GAMMAS:
                    for lr in LEARNING_RATES:
                        runs.append((grid_name(env, algo, gamma, lr, seed),
                                     ["--env", env, "--algo", algo, "--gamma", str(gamma), "--lr", str(lr),
                                      "--seed", str(seed), "--test-seed", "3000", "--group", f"grid-{env}-{algo}"]))
    return runs


def grid_score(env, algo, gamma, lr):
    """Average test reward over the seeds. Ties (e.g. several perfect 500s on CartPole) are broken by
    the mean reward of the last 20 training episodes."""
    test_rewards = []
    tail_rewards = []
    for seed in GRID_SEEDS:
        with open(f"results/{grid_name(env, algo, gamma, lr, seed)}.json") as f:
            result = json.load(f)
        test_rewards.append(np.mean(result["test_rewards"]))
        tail_rewards.append(np.mean(result["history"]["reward"][-20:]))
    return float(np.mean(test_rewards)), float(np.mean(tail_rewards))


def choose_best():
    best = {}
    for env in ENVIRONMENTS:
        for algo in ALGORITHMS:
            scores = {}
            for gamma in GAMMAS:
                for lr in LEARNING_RATES:
                    scores[(gamma, lr)] = grid_score(env, algo, gamma, lr)
            gamma, lr = max(scores, key=scores.get)
            best[f"{short(env)}_{algo}"] = {"gamma": gamma, "lr": lr, "grid_test_reward": scores[(gamma, lr)][0]}
            print(f"best for {env} {algo}: gamma {gamma}, lr {lr}, test reward {scores[(gamma, lr)][0]:.1f}")
    with open("best_settings.json", "w") as f:
        json.dump(best, f, indent=2)
    return best


def final_runs(best):
    runs = []
    for env in ENVIRONMENTS:
        for algo in ALGORITHMS:
            setting = best[f"{short(env)}_{algo}"]
            for seed in FINAL_SEEDS:
                arguments = ["--env", env, "--algo", algo, "--gamma", str(setting["gamma"]),
                             "--lr", str(setting["lr"]), "--seed", str(seed), "--test-seed", "1000"]
                video = ["--video"] if seed == FINAL_SEEDS[0] else []
                runs.append((f"final_{short(env)}_{algo}_s{seed}", arguments + ["--group", f"final-{env}"] + video))
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10, help="how many runs at the same time")
    args = parser.parse_args()
    run_all(grid_runs(), args.jobs)
    run_all(final_runs(choose_best()), args.jobs)


if __name__ == "__main__":
    main()
