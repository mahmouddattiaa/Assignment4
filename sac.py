"""SAC: Soft Actor-Critic for discrete action spaces (Christodoulou, 2019).

Standard SAC targets continuous actions; this discrete variant adapts it for
finite action spaces:
  Actor    : state -> probability of each discrete action
  2 Critics: state -> Q value of every action; takes min(Q1, Q2)

SAC maximizes expected return + alpha * entropy using a fixed temperature alpha,
replay memory (off-policy), MSE critic loss, and Polyak-averaged target critics.
"""

import copy

import numpy as np
import torch

from networks import make_network


class ReplayMemory:
    """Fixed-size arrays; when full, the oldest transition is overwritten."""

    def __init__(self, capacity, n_inputs):
        self.capacity = capacity
        self.states = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def push(self, state, action, reward, next_state, terminated):
        i = self.position
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.terminated[i] = terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        i = np.random.randint(0, self.size, batch_size)
        return (
            torch.from_numpy(self.states[i]),
            torch.from_numpy(self.actions[i]),
            torch.from_numpy(self.rewards[i]),
            torch.from_numpy(self.next_states[i]),
            torch.from_numpy(self.terminated[i]),
        )


class SACAgent:
    def __init__(self, n_inputs, n_actions, gamma=0.99, lr=1e-3, memory_size=50000,
                 batch_size=128, tau=0.005, alpha=0.2):
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.alpha = alpha

        self.actor = make_network(n_inputs, n_actions)
        self.critic1 = make_network(n_inputs, n_actions)
        self.critic2 = make_network(n_inputs, n_actions)
        self.target1 = copy.deepcopy(self.critic1)
        self.target2 = copy.deepcopy(self.critic2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=lr
        )
        self.memory = ReplayMemory(memory_size, n_inputs)

    def select_action(self, state, greedy=False):
        """state: 1D numpy array (n_inputs,). Returns a Python int action."""
        state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(state_t)
            if greedy:
                return int(logits.argmax(dim=1).item())
            return int(torch.distributions.Categorical(logits=logits).sample().item())

    def learn(self):
        states, actions, rewards, next_states, terminated = self.memory.sample(self.batch_size)

        # 1. Critics: target = r + gamma * E[min(Q1', Q2') - alpha * log pi(a'|s')]
        with torch.no_grad():
            next_log_probs = torch.log_softmax(self.actor(next_states), dim=1)
            next_probs = next_log_probs.exp()
            next_q = torch.min(self.target1(next_states), self.target2(next_states))
            next_value = (next_probs * (next_q - self.alpha * next_log_probs)).sum(dim=1)
            target = rewards + self.gamma * (1.0 - terminated) * next_value

        q1 = self.critic1(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2 = self.critic2(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        critic_loss = (
            torch.nn.functional.mse_loss(q1, target)
            + torch.nn.functional.mse_loss(q2, target)
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 2. Actor: maximize E[min(Q1, Q2) - alpha * log pi(a|s)]
        log_probs = torch.log_softmax(self.actor(states), dim=1)
        probs = log_probs.exp()
        with torch.no_grad():
            q = torch.min(self.critic1(states), self.critic2(states))
        actor_loss = (probs * (self.alpha * log_probs - q)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        entropy = -(probs * log_probs).sum(dim=1).mean().detach()

        # 3. Target networks slowly follow the critics (Polyak averaging)
        with torch.no_grad():
            for critic, slow in [(self.critic1, self.target1), (self.critic2, self.target2)]:
                for w, w_slow in zip(critic.parameters(), slow.parameters()):
                    w_slow.mul_(1.0 - self.tau).add_(self.tau * w)

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy.item(),
            "alpha": self.alpha,
        }
