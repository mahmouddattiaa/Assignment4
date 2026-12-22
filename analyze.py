"""Make the figures and tables of the report from results/*.json.

    python analyze.py

Creates, for each game:
  figures/<game>_grid.png            grid search: test duration for every gamma x learning rate
  figures/<game>_learning.png        training reward against steps and against time
  figures/<game>_test_durations.png  duration of every test episode
and summary.md with all the numbers.

ddqn_results/ holds the DDQN results of Assignment 3 (3 seeds per game), for the comparison.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")                 # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from envs import ENVIRONMENTS
from tune import FINAL_SEEDS, GAMMAS, GRID_SEEDS, LEARNING_RATES, grid_name, short

ALGORITHMS = ["sac", "ppo", "a2c"]
COLORS = {"sac": "#257de0", "ppo": "#f47230", "a2c": "#00b894", "ddqn": "#666666"}
MAX_STEPS = {"CartPole-v1": 500, "Acrobot-v1": 500, "MountainCar-v0": 200}
SOLVED = {"CartPole-v1": 475, "Acrobot-v1": -100, "MountainCar-v0": -110}      # average reward
BLUES = LinearSegmentedColormap.from_list("blues", ["#eaf3fe", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "text.color": "#191919", "grid.color": "#e7e7e7"})


def load(path):
    with open(path) as f:
        return json.load(f)


def final_results(env, algo, prefix="final"):
    return [load(f"results/{prefix}_{short(env)}_{algo}_s{seed}.json") for seed in FINAL_SEEDS]


def ddqn_results(env):
    results = []
    for seed in [0, 1, 2]:
        r = load(f"ddqn_results/{short(env)}_baseline_ddqn_s{seed}.json")
        r["history"]["step"] = list(np.cumsum(r["history"]["length"]))
        results.append(r)
    return results


def successes(env, durations):
    """CartPole: survived all 500 steps. Acrobot / MountainCar: reached the goal before the time limit."""
    durations = np.array(durations)
    if env == "CartPole-v1":
        count = np.sum(durations >= 500)
    else:
        count = np.sum(durations < MAX_STEPS[env])
    return f"{count}/{len(durations)}"


def average_20(rewards):
    """Average of the last 20 episodes, at every episode."""
    return np.array([np.mean(rewards[max(0, i - 19):i + 1]) for i in range(len(rewards))])


def solved_at(env, result):
    """(steps, seconds) when the 20-episode average first reached the solved level, or None."""
    averages = average_20(result["history"]["reward"])
    for i in range(19, len(averages)):
        if averages[i] >= SOLVED[env]:
            step = result["history"]["step"][i]
            return step, result["training_time_s"] * step / result["total_steps"]
    return None


def grid_figure(env, lines):
    best = load("best_settings.json")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    lines.append(f"\n### {env}: grid search (mean test duration of 2 seeds, 100 test episodes each)\n")
    lines.append("| Algorithm | Learning rate | " + " | ".join(f"γ = {g}" for g in GAMMAS) + " |")
    lines.append("| --- | --- |" + " --- |" * len(GAMMAS))
    limits = (0, 500) if env == "CartPole-v1" else (-MAX_STEPS[env], -80)
    for ax, algo in zip(axes, ALGORITHMS):
        durations = np.zeros((len(LEARNING_RATES), len(GAMMAS)))
        for i, lr in enumerate(LEARNING_RATES):
            for j, gamma in enumerate(GAMMAS):
                values = []
                for seed in GRID_SEEDS:
                    values = values + load(f"results/{grid_name(env, algo, gamma, lr, seed)}.json")["test_durations"]
                durations[i, j] = np.mean(values)
            lines.append(f"| {algo.upper()} | {lr} | " + " | ".join(f"{d:.1f}" for d in durations[i]) + " |")
        quality = durations if env == "CartPole-v1" else -durations          # darker = better
        ax.imshow(quality, cmap=BLUES, vmin=limits[0], vmax=limits[1], aspect="auto")
        for i in range(len(LEARNING_RATES)):
            for j in range(len(GAMMAS)):
                dark = (quality[i, j] - limits[0]) / (limits[1] - limits[0]) > 0.5
                ax.text(j, i, f"{durations[i, j]:.0f}", ha="center", va="center", color="white" if dark else "#191919")
        setting = best[f"{short(env)}_{algo}"]
        i, j = LEARNING_RATES.index(setting["lr"]), GAMMAS.index(setting["gamma"])
        ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor="#f47230", linewidth=3))
        ax.set_xticks(range(len(GAMMAS)), GAMMAS)
        ax.set_yticks(range(len(LEARNING_RATES)), ["0.001", "0.0001", "0.00001"])
        ax.set_xlabel("Discount factor γ")
        ax.set_title(algo.upper())
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Learning rate")
    better = "longer" if env == "CartPole-v1" else "shorter"
    fig.suptitle(f"{env}: mean test duration in steps ({better} = better = darker; orange box = chosen)")
    fig.savefig(f"figures/{short(env)}_grid.png", dpi=120)
    plt.close(fig)


def learning_figure(env):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True, constrained_layout=True)
    for algo in ALGORITHMS + ["ddqn"]:
        runs = ddqn_results(env) if algo == "ddqn" else final_results(env, algo)
        last_step = min(r["history"]["step"][-1] for r in runs)
        first_step = max(r["history"]["step"][19] for r in runs)
        grid = np.geomspace(first_step, last_step, 300)
        curves = np.array([np.interp(grid, r["history"]["step"][19:], average_20(r["history"]["reward"])[19:])
                           for r in runs])
        seconds = np.mean([r["training_time_s"] / r["total_steps"] for r in runs])
        for ax, x in [(axes[0], grid), (axes[1], grid * seconds)]:
            ax.plot(x, curves.mean(axis=0), color=COLORS[algo], linewidth=2, label=algo.upper(),
                    linestyle="--" if algo == "ddqn" else "-")
            ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=COLORS[algo], alpha=0.12, linewidth=0)
    for ax, label in [(axes[0], "Environment steps (log scale)"), (axes[1], "Training time in seconds (log scale)")]:
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.axhline(SOLVED[env], color="#191919", linewidth=1, linestyle=":", label="solved level")
    axes[0].set_ylabel("Training reward (20-episode average)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle(f"{env}: training reward, mean of 3 seeds (band = worst to best seed). DDQN is from Assignment 3")
    fig.savefig(f"figures/{short(env)}_learning.png", dpi=120)
    plt.close(fig)


def test_figure(env):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True, constrained_layout=True)
    for ax, algo in zip(axes, ALGORITHMS + ["ddqn"]):
        runs = ddqn_results(env) if algo == "ddqn" else final_results(env, algo)
        pooled = []
        for i, r in enumerate(runs):
            d = r["test_durations"]
            pooled = pooled + d
            ax.scatter(np.arange(100) + 100 * i, d, s=10, color=COLORS[algo])
            if i > 0:
                ax.axvline(100 * i, color="#c2c2c2", linewidth=1)
        ax.set_xticks([50, 150, 250], ["seed 1", "seed 2", "seed 3"])
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"{algo.upper()}{' (Assignment 3)' if algo == 'ddqn' else ''}\n"
                     f"{np.mean(pooled):.1f} ± {np.std(pooled):.1f} steps, {successes(env, pooled)} succeed",
                     fontsize=10)
        ax.set_ylim(0, MAX_STEPS[env] * 1.05)
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Duration (steps)")
    fig.suptitle(f"{env}: duration of each of the 100 test episodes, for each of the 3 trained agents")
    fig.savefig(f"figures/{short(env)}_test_durations.png", dpi=120)
    plt.close(fig)


def result_table(env, lines):
    lines.append(f"\n### {env}: final agents (3 new seeds, 100 test episodes each)\n")
    lines.append("| Algorithm | γ | lr | Training steps | Training time (s) | ms per step | "
                 "Solved after (steps, per seed) | Solved after (s, mean) | Test duration per seed | "
                 "Test duration (all) | Success |")
    lines.append("| --- |" + " --- |" * 10)
    for algo in ALGORITHMS + ["ddqn"]:
        runs = ddqn_results(env) if algo == "ddqn" else final_results(env, algo)
        setting = {"gamma": runs[0]["config"]["gamma"], "lr": runs[0]["config"]["lr"]}
        pooled = sum([r["test_durations"] for r in runs], [])
        steps = np.mean([r["total_steps"] for r in runs])
        seconds = np.mean([r["training_time_s"] for r in runs])
        solved = [solved_at(env, r) for r in runs]
        solved_steps = ", ".join("never" if s is None else f"{s[0]:,}" for s in solved)
        times = [s[1] for s in solved if s is not None]
        solved_time = f"{np.mean(times):.0f}" if len(times) == len(runs) else f"{len(times)}/{len(runs)} seeds"
        per_seed = ", ".join(f"{np.mean(r['test_durations']):.1f}" for r in runs)
        lines.append(f"| {algo.upper()} | {setting['gamma']} | {setting['lr']} | {steps:,.0f} | {seconds:.0f} | "
                     f"{1000 * seconds / steps:.2f} | {solved_steps} | {solved_time} | {per_seed} | "
                     f"{np.mean(pooled):.1f} ± {np.std(pooled):.1f} | {successes(env, pooled)} |")


def main():
    os.makedirs("figures", exist_ok=True)
    lines = ["# Experiment summary (generated by analyze.py)"]
    for env in ENVIRONMENTS:
        lines.append(f"\n## {env}")
        grid_figure(env, lines)
        result_table(env, lines)
        learning_figure(env)
        test_figure(env)
    with open("summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote figures/ and summary.md")


if __name__ == "__main__":
    main()
