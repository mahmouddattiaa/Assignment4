# Assignment 4 Report: SAC, PPO and A2C on Classic Control

**Team:** Youssef Mohamed Abdelfatah (1220299), Mahmoud Mohamed Attia (4230175)
**W&B report (all runs, charts and videos):** https://forge.coreweave.com/wandb/mahmoudhodavic1-uni/RL-Assignment4-PolicyGradient/reports/CMPS458-Assignment-4-SAC-PPO-A2C-on-Classic-Control--VmlldzoxODQ2ODA2MA

## 1. Outcome summary

All three algorithms are implemented in PyTorch on unmodified Gymnasium environments without reward shaping, state scaling, GAE, or best-checkpoint selection. Each row below is 3 agents trained from scratch with the tuned settings, tested for 100 deterministic episodes each (300 total) using the **final trained weights**.

| Test duration (steps) | SAC | PPO | A2C (bonus) | DDQN (Assignment 3) |
| --- | --- | --- | --- | --- |
| CartPole-v1 (longer is better, max 500) | **500.0 ± 0.0** | **500.0 ± 0.0** | **500.0 ± 0.0** | 489.8 ± 22.9 |
| Acrobot-v1 (shorter is better) | 254.4 ± 173.4 | **92.9 ± 18.2** | 500.0 ± 0.0 | **82.9 ± 28.8** |
| MountainCar-v0 (shorter is better) | 200.0 ± 0.0 | 200.0 ± 0.0 | 200.0 ± 0.0 | 120.3 ± 26.1\* |

\*Assignment 3's DDQN used a shaped energy reward on MountainCar and saved the best training-average weights; here all three environments are unmodified.

| Training time per agent (s) | SAC | PPO | A2C (bonus) | DDQN (Assignment 3) |
| --- | --- | --- | --- | --- |
| CartPole-v1 | 221 | 127 | **98** | 248 |
| Acrobot-v1 | 223 | 231 | **176** | **65** |
| MountainCar-v0 | 318 | 183 | **141** | 596 |

- **CartPole-v1:** All three algorithms solved 300/300 test episodes. A2C trained fastest in wall-clock time (98 s) and SAC used the fewest environment steps (60k vs. 200k).
- **Acrobot-v1:** Clear split across algorithms. PPO solved 300/300 (`92.9 ± 18.2`), SAC partially solved 207/300 (`254.4 ± 173.4`), and A2C failed 0/300 (`500.0 ± 0.0`).
- **MountainCar-v0:** All three failed completely (`200.0 ± 0.0`, 0/300) across the entire grid search and all final runs. Without reward shaping, a sparse `-1` per step gives no learning signal until an episode reaches the flag.

### Method

| | SAC | PPO | A2C (bonus) |
| --- | --- | --- | --- |
| Type | Off-policy: learns from a replay memory (50k) | On-policy: 4 epochs over each rollout, then discards it | On-policy: 1 update per rollout, then discards it |
| Networks | Actor + 2 Q-critics + 2 Polyak target critics | Actor + V-critic | Actor + V-critic |
| Advantage / Target | Twin critics with `min(Q1, Q2)`, MSE loss | Discounted rewards-to-go $R_t$, $A_t = R_t - V(s_t)$ | 1-step TD error $r + \gamma V(s') - V(s)$ |
| How it explores | Fixed entropy temperature $\alpha = 0.2$ | Samples from policy + entropy bonus (`0.01`) | Samples from policy + entropy bonus (`0.01`) |
| Data before an update | Every 2 steps after 1,000 warmup steps (batch 128) | 1,024 steps (single env), mini-batches of 64 | 32 steps (single env) |
| Training steps (CartPole / Acrobot / MountainCar) | 60k / 60k / 100k | 200k / 300k / 300k | 200k / 300k / 300k |

- **Networks:** 2 hidden layers of 128 ReLU units, matching the Q-network size in Assignment 3.
- **Unmodified environments:** No state scaling and no energy reward shaping on MountainCar-v0, so sparse-reward failures show up honestly.
- **Minimal baseline setup:** Single environment (no parallel workers), no GAE, no advantage normalization, and no gradient clipping.
- **Discrete SAC:** Standard SAC is designed for continuous actions. We use the discrete variant (Christodoulou, 2019) with discrete action probabilities, the **minimum of two critics** `min(Q1, Q2)`, MSE critic loss, and a fixed temperature `alpha = 0.2`.
- **Final-weight evaluation:** After training ends, we test the final policy weights over 100 deterministic episodes instead of cherry-picking the best mid-training checkpoint.

### Hyperparameter tuning

Grid search over **γ ∈ {0.5, 0.7, 0.9, 0.99}** and **learning rate ∈ {1e-3, 1e-4, 1e-5}** for every algorithm and environment with 2 seeds (**216 grid runs**). We added `γ = 0.99` to `{0.5, 0.7, 0.9}` because it was the best setting in Assignment 3. Ties in test reward are broken by the mean reward of the last 20 training episodes. Each chosen setting was then trained from scratch with **3 new seeds** (**27 final runs**, **243 runs total**) and tested on separate seeds (1000–1099).

| | SAC | PPO | A2C (bonus) |
| --- | --- | --- | --- |
| CartPole-v1 | γ 0.99, lr 0.001 | γ 0.99, lr 0.0001 | γ 0.99, lr 0.001 |
| Acrobot-v1 | γ 0.99, lr 1e-5 | γ 0.99, lr 0.001 | γ 0.9, lr 0.001 |
| MountainCar-v0 | γ 0.5\*, lr 0.001 | γ 0.5\*, lr 0.001 | γ 0.5\*, lr 0.001 |

\*On MountainCar-v0, all 12 grid combinations scored `-200.0`, so `max()` defaulted to the first tied cell (`γ = 0.5, lr = 0.001`).

---

## 2. Question 1: each environment

"Solved" means the 20-episode training average reached 475 (CartPole), −100 (Acrobot), or −110 (MountainCar).

### 2.1 CartPole-v1

![CartPole grid search](figures/cartpole_grid.png)

**Training time and performance**

| | SAC | PPO | A2C (bonus) |
| --- | --- | --- | --- |
| Training time | 221 s | 127 s | **98 s** |
| Time per step | 3.69 ms | 0.63 ms | **0.49 ms** |
| Solved after (3 seeds) | 48.8k, never, never (1/3 seeds) | 82.6k, 66.3k, 79.4k (mean 48 s) | 96.0k, 96.9k, 125.0k (mean 52 s) |
| Test duration | **500.0 ± 0.0** | **500.0 ± 0.0** | **500.0 ± 0.0** |

- All three algorithms achieved 300/300 successful test episodes.
- **PPO** solved fastest in wall-clock time to the solved threshold (mean 48 s) and climbed smoothly without crashing.
- **A2C** was fastest per step (0.49 ms) and finished 200k steps in 98 s, though it hit the solved level slightly later (mean 52 s).
- **SAC** needed the fewest environment steps (60k total) and started improving earliest (~3k–10k steps), but each step cost 6–7× longer than PPO/A2C. On 2 of 3 seeds its *training* average stayed just under 475 because fixed `alpha = 0.2` keeps actions stochastic during training; once evaluated deterministically, all 3 seeds scored 500.0.

![CartPole training](figures/cartpole_learning.png)

**Stability**

- All three held the pole for all 500 steps in 300/300 test episodes.
- During training, **PPO climbed steadily and stayed near 500**. **A2C** climbed to ~250 around 40k steps and then collapsed down to ~60 around 50k–60k steps before recovering — a direct example of why PPO's clipping helps stabilize Actor-Critic training.

![CartPole test durations](figures/cartpole_test_durations.png)

**How well suited is Policy Gradient?** Very well suited. CartPole gives a `+1` reward on every step, so even short random episodes provide immediate feedback for the Critic and Actor.

### 2.2 Acrobot-v1

![Acrobot grid search](figures/acrobot_grid.png)

**Training time and performance**

| | SAC | PPO | A2C (bonus) |
| --- | --- | --- | --- |
| Training time | 223 s | 231 s | **176 s** |
| Time per step | 3.71 ms | 0.77 ms | **0.59 ms** |
| Solved after (3 seeds) | never, never, 29.2k (1/3 seeds) | 78.0k, 57.5k, 30.3k (mean 43 s) | never, never, never (0/3 seeds) |
| Test duration | 254.4 ± 173.4 | **92.9 ± 18.2** | 500.0 ± 0.0 |

- **PPO is the clear Policy Gradient winner here:** 300/300 successes, `92.9 ± 18.2` steps, solved in 30k–78k steps (mean 43 s).
- **SAC partially solved Acrobot:** 207/300 successes (`472.3, 130.2, 160.8` across seeds — `17/100`, `100/100`, `90/100`). Because using `min(Q1, Q2)` with fixed `alpha = 0.2` is pessimistic when every step returns `-1`, both `lr = 1e-3` and `1e-4` stayed stuck at `500.0` in the grid search; only `lr = 1e-5` with `γ = 0.99` broke through (`200.8` in grid).
- **A2C failed all 3 final seeds** (`500.0 ± 0.0`, 0/300). Even though `γ = 0.9, lr = 1e-3` reached `305.9` in the grid search, final training curves only showed brief spikes near `-400` before falling back to `-500`.

![Acrobot training](figures/acrobot_learning.png)

**Stability**

- PPO reached ~`-100` quickly, dipped once to ~`-240` around 120k–140k steps, then recovered and stayed solved through 300k steps with tight test variance (std `18.2`).
- SAC varied heavily by seed (`std 173.4`): seed 2 succeeded 100/100, seed 3 succeeded 90/100, and seed 1 timed out on 83/100 episodes.
- A2C never stabilized; with a 1-step TD advantage and no clipping or multi-step returns, delayed credit across ~90 steps washed out.

![Acrobot test durations](figures/acrobot_test_durations.png)

**How well suited is Policy Gradient?** Works well with **PPO** once it discovers the first swing-up (`γ = 0.99`), because discounted rewards-to-go and clipping carry credit cleanly back across the episode. Plain 1-step **A2C** and pessimistic fixed-`alpha` **SAC** both struggle with the `-1` per step delayed reward.

### 2.3 MountainCar-v0

![MountainCar grid search](figures/mountaincar_grid.png)

**Training time and performance**

| | SAC | PPO | A2C (bonus) |
| --- | --- | --- | --- |
| Training time | 318 s | 183 s | **141 s** |
| Time per step | 3.18 ms | 0.61 ms | **0.47 ms** |
| Solved after (3 seeds) | never (0/3) | never (0/3) | never (0/3) |
| Test duration | 200.0 ± 0.0 | 200.0 ± 0.0 | 200.0 ± 0.0 |

- **Every single run failed.** All 216 grid cells and all 9 final runs ended at `200.0 ± 0.0` (0/300 successes).

![MountainCar training](figures/mountaincar_learning.png)

**Stability**

- Flat at `-200` for the entire training budget across all three algorithms and all three seeds.

![MountainCar test durations](figures/mountaincar_test_durations.png)

**How well suited is Policy Gradient?** Poorly suited on raw sparse-reward MountainCar. Every step returns `-1` until the car reaches the flag, and a policy starting near random almost never builds enough momentum in 200 steps to reach it. When every episode scores `-200`, all trajectories look equally bad, the Advantage gives no direction toward the goal, and neither on-policy sampling nor fixed-`alpha` discrete SAC can discover the winning strategy without reward shaping or stronger exploration.

---

## 3. Question 2: Policy Gradient compared with DDQN

| | SAC | PPO | A2C (bonus) | DDQN (Assignment 3) | Better |
| --- | --- | --- | --- | --- | --- |
| CartPole: test duration | **500.0 ± 0.0** | **500.0 ± 0.0** | **500.0 ± 0.0** | 489.8 ± 22.9 | Policy Gradient / SAC |
| CartPole: episodes lasting 500 steps | **300/300** | **300/300** | **300/300** | 234/300 | Policy Gradient / SAC |
| Acrobot: test duration | 254.4 ± 173.4 | 92.9 ± 18.2 | 500.0 ± 0.0 | **82.9 ± 28.8** | DDQN (avg) / PPO (std) |
| Acrobot: success rate | 207/300 | **300/300** | 0/300 | 299/300 | PPO / DDQN |
| MountainCar: test duration | 200.0 (0/300) | 200.0 (0/300) | 200.0 (0/300) | 120.3 (286/300)\* | See caveat below |
| Steps until solved, CartPole | 48.8k (1/3); 60k total | 66k–83k | 96k–125k | **31k–51k** | DDQN |
| Steps until solved, Acrobot | 29.2k (1/3); 60k total | 30k–78k | never | **19k–21k** | DDQN |
| Training time, CartPole | 221 s | 127 s | **98 s** | 248 s | A2C / PPO |
| Training time, Acrobot | 223 s | 231 s | 176 s | **65 s** | DDQN |

- **Stability on CartPole:** SAC, PPO, and A2C all hit 300/300 test episodes, whereas DDQN climbed toward 500, dropped sharply around 100k steps, and finished at 234/300.
- **Sample efficiency:** Off-policy **DDQN** and **SAC** need far fewer environment steps than on-policy **PPO** and **A2C** because they reuse past transitions from a replay buffer instead of throwing batches away. On CartPole, SAC only ran 60k total steps (vs. 200k for PPO/A2C and 122k for DDQN) and still hit `500.0 ± 0.0` (`300/300`).
- **Acrobot trade-off:** DDQN solved fastest in both steps (19k–21k) and wall-clock time (65 s, 38k total steps) with the shortest mean duration (`82.9 ± 28.8`, `299/300`). **PPO** had tighter consistency (`std 18.2`) and `300/300` successes. **SAC** only needed 60k total steps but was hurt by `min(Q1, Q2)` pessimism with fixed `alpha = 0.2`, finishing at `254.4 ± 173.4` (`207/300`).
- **\*MountainCar comparison caveat:** The Assignment 3 DDQN results are **not** directly comparable on MountainCar, because Assignment 3 used energy-based reward shaping and saved the best training-average checkpoint. Under our unmodified environment here, SAC, PPO, and A2C all failed (`0/300`).

---

## 4. Question 3: do the best hyperparameters match Assignment 3?

| | Assignment 3 (DQN/DDQN) | Assignment 4 | Match? |
| --- | --- | --- | --- |
| CartPole: γ | 0.99 | 0.99 for all three | Yes |
| CartPole: learning rate | 0.0003 | 0.001 (SAC, A2C), 0.0001 (PPO) | Close / No |
| Acrobot: γ | 0.99 | 0.99 (SAC, PPO), 0.9 (A2C) | Mostly |
| Acrobot: learning rate | 0.001 | 0.001 (PPO, A2C), 1e-5 (SAC) | Mostly / No |
| MountainCar: γ | 0.99 | Tie at `-200` (all γ failed) | Not meaningful |
| MountainCar: learning rate | 0.001 | Tie at `-200` (all lr failed) | Not meaningful |

- **Discount factor (γ) matches when the task is learnable**, because γ depends on the environment horizon rather than the algorithm. On Acrobot, the goal is ~80–100 steps away: with `γ = 0.99`, a reward 100 steps later still carries 37% weight ($0.99^{100}$), versus 0.003% at `γ = 0.9` and essentially 0% at `γ = 0.5`. On CartPole, `γ = 0.99` beat lower values for every algorithm.
- **MountainCar shows hyperparameters cannot fix missing exploration.** Every `(γ, lr)` pair in the grid scored `-200.0`, so `best_settings.json` only picked `(0.5, 0.001)` as the first tie.
- **Learning rate depends on the algorithm:**
  - On **CartPole**, PPO tied at `500.0` for both `0.001` and `0.0001`, with `0.0001` winning the tail-reward tie-break. A2C and SAC needed `0.001` to reach `500.0`.
  - On **Acrobot**, PPO solved reliably at `0.001`, while **SAC** only broke past `-500` at `1e-5`. Using `min(Q1, Q2)` with fixed `alpha = 0.2`, larger learning rates destabilized Q-estimates on the `-1`-per-step reward.
  - Across **every game**, `lr = 1e-5` was completely unusable for **A2C** (`9.3` on CartPole, `500.0` on Acrobot, `200.0` on MountainCar).

---

## 5. Conclusions

- **PPO** is the most reliable algorithm in this assignment: 300/300 on CartPole (`500.0`), 300/300 on Acrobot (`92.9 ± 18.2`), and steadier training curves than A2C and DDQN.
- **A2C (bonus)** shows why plain 1-step Actor-Critic needs PPO's improvements. It is fast per step and solves CartPole (after a mid-training dip), but it collapses on Acrobot (`0/300`).
- **Discrete SAC** (using `min(Q1, Q2)` and fixed `alpha = 0.2`) is sample-efficient on CartPole (60k steps, 300/300) but pessimistic on Acrobot (`207/300`, high variance across seeds).
- **Raw MountainCar-v0** exposes the main limitation of standard Policy Gradient and fixed-`alpha` SAC: without reward shaping or stronger exploration, sparse rewards produce zero learning (`0/300` across all 3 algorithms).

## 6. References

- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Haarnoja et al. (2018), *Soft Actor-Critic*
- Christodoulou (2019), *Soft Actor-Critic for Discrete Action Settings*
- OpenAI Spinning Up: [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html), [SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html)
