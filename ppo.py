"""PPO: Proximal Policy Optimization (clipped version).

Same actor and critic as A2C. PPO computes discounted rewards-to-go R_t and
advantages A_t = R_t - V(s_t), then updates the policy over multiple epochs on
the same rollout while clipping the probability ratio:

  ratio      = pi_new(a|s) / pi_old(a|s)
  actor loss = -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)
  critic loss = (V(s) - R_t)^2
"""

import torch
from torch.distributions import Categorical

from a2c import A2CAgent
from networks import compute_returns_to_go


class PPOAgent(A2CAgent):
    def __init__(self, n_inputs, n_actions, gamma=0.99, lr=1e-3, entropy_coef=0.01,
                 clip=0.2, epochs=4, batch_size=64):
        super().__init__(n_inputs, n_actions, gamma=gamma, lr=lr, entropy_coef=entropy_coef)
        self.clip = clip
        self.epochs = epochs
        self.batch_size = batch_size

    def learn(self, rollout):
        states, actions, rewards, next_states, terminated, finished = rollout

        with torch.no_grad():
            values = self.critic(states).squeeze(-1)
            next_values = self.critic(next_states).squeeze(-1)
            returns = compute_returns_to_go(rewards, next_values, terminated, finished, self.gamma)
            advantages = returns - values
            old_log_probs = Categorical(logits=self.actor(states)).log_prob(actions)

        n = len(states)
        for _ in range(self.epochs):
            order = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                adv = advantages[idx]

                policy = Categorical(logits=self.actor(states[idx]))
                val = self.critic(states[idx]).squeeze(-1)

                ratio = torch.exp(policy.log_prob(actions[idx]) - old_log_probs[idx])
                clipped_ratio = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip)
                actor_loss = -torch.min(ratio * adv, clipped_ratio * adv).mean()
                critic_loss = ((val - returns[idx]) ** 2).mean()
                entropy = policy.entropy().mean()

                self.actor_optimizer.zero_grad()
                (actor_loss - self.entropy_coef * entropy).backward()
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy.item(),
        }
