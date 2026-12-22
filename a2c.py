"""A2C: Advantage Actor-Critic.

  Actor  : state -> probability of each action  (the policy)
  Critic : state -> V(s), estimated state value

Using the 1-step TD error as the advantage estimate:
  advantage   = r + gamma * V(s') - V(s)
  actor loss  = -log(pi(a|s)) * advantage
  critic loss = 0.5 * advantage^2
  entropy     = bonus encouraging exploration

The data is used for ONE update and then discarded (on-policy).
"""

import torch
from torch.distributions import Categorical

from networks import make_network


class A2CAgent:
    def __init__(self, n_inputs, n_actions, gamma=0.99, lr=1e-3, entropy_coef=0.01):
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        self.actor = make_network(n_inputs, n_actions)
        self.critic = make_network(n_inputs, 1)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)

    def select_action(self, state, greedy=False):
        """state: 1D numpy array (n_inputs,). Returns a Python int action."""
        state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(state_t)
            if greedy:
                return int(logits.argmax(dim=1).item())
            return int(Categorical(logits=logits).sample().item())

    def learn(self, rollout):
        states, actions, rewards, next_states, terminated, finished = rollout

        values = self.critic(states).squeeze(-1)
        with torch.no_grad():
            next_values = self.critic(next_states).squeeze(-1)
            td_target = rewards + self.gamma * next_values * (1.0 - terminated)
        advantage = td_target - values

        policy = Categorical(logits=self.actor(states))
        actor_loss = -(policy.log_prob(actions) * advantage.detach()).mean()
        entropy = policy.entropy().mean()
        critic_loss = 0.5 * advantage.pow(2).mean()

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
