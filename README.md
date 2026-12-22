# SAC, PPO and A2C on Classic Control (CMPS458 Assignment 4)

PyTorch implementations of **SAC**, **PPO** and **A2C**, trained on **CartPole-v1**, **Acrobot-v1** and **MountainCar-v0**,
with a grid search over the discount factor and the learning rate. Experiments are tracked with **Weights & Biases**.

See **[REPORT.md](REPORT.md)** for the results and the answers to the questions, the **[Weights & Biases report](https://forge.coreweave.com/wandb/mahmoudhodavic1-uni/RL-Assignment4-PolicyGradient/reports/CMPS458-Assignment-4-SAC-PPO-A2C-on-Classic-Control--VmlldzoxODQ2ODA2MA)** for the interactive charts and logs, and **[`videos/`](videos/)** for the recorded agent videos.

| File | What it contains |
| --- | --- |
| `envs.py` | Unmodified Gymnasium classic-control environments (no shaping or scaling wrappers) |
| `networks.py` | The neural network (2×128 ReLU) and discounted rewards-to-go helper |
| `a2c.py`, `ppo.py`, `sac.py` | PyTorch implementations of A2C (bonus), PPO-Clip, and Discrete SAC |
| `train.py` | Trains one agent in a single environment, logs to W&B, tests the final weights for 100 episodes, records a video |
| `tune.py` | Grid search, then the final runs with the best settings (243 runs) |
| `analyze.py` | Makes `figures/` and `summary.md` from `results/` |
| `results/`, `models/`, `videos/`, `figures/` | Output of the experiments |
| `best_settings.json` | The settings chosen by the grid search |
| `ddqn_results/` | DDQN results of Assignment 3, used for the comparison |

## Setup (Python 3.10 to 3.13)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
wandb login
```

To run without a W&B account: `export WANDB_MODE=offline`. Upload later with `wandb sync wandb/offline-run-*`.

## Run

```bash
python train.py --env CartPole-v1 --algo ppo --video          # one agent
python train.py --env Acrobot-v1 --algo sac --gamma 0.9 --lr 0.0001
python tune.py                                                # full grid search + final runs (243 runs)
python analyze.py                                             # figures and summary.md
```

`tune.py` skips runs that already have a file in `results/`. Delete `results/` first to repeat everything.
