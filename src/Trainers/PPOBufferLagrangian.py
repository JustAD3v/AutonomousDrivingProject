import numpy as np
import torch

from Trainers.PPOBuffer import PPOBuffer

class PPOBufferLagrangian(PPOBuffer):
    """PPOBuffer that also keeps the per-step cost and the cost critic value, and runs
    a second GAE pass on them, so the actor gets a cost advantage next to the reward
    advantage.

    The two extra fields are read from the END of the pushed tuple (x[-2] = cost,
    x[-1] = cost critic value) instead of fixed indices, so this class can be combined
    with PPOBufferExtended (which owns x[5] and x[6]) for the WocaR variant.
    """

    def __init__(self, buffer_size, device, gamma, lm, cost_gamma, cost_lm):
        self.cost_gamma = cost_gamma
        self.cost_lm = cost_lm
        super().__init__(buffer_size, device, gamma, lm)

    def reset(self):
        super().reset()
        self.cost_advantage_buffer = np.zeros(self.buffer_size)
        self.cost_return_buffer = np.zeros(self.buffer_size)
        self.episode_costs = []

    def push(self, state_tuple):
        super().push(state_tuple)

    def merge(self, PPOBuffer_list):
        self.cost_advantage_buffer = np.array([])
        self.cost_return_buffer = np.array([])
        for worker_PPOBuffer in PPOBuffer_list:
            self.cost_advantage_buffer = np.concatenate((self.cost_advantage_buffer,
                                                         worker_PPOBuffer.cost_advantage_buffer))
            self.cost_return_buffer = np.concatenate((self.cost_return_buffer,
                                                      worker_PPOBuffer.cost_return_buffer))
            self.episode_costs += worker_PPOBuffer.episode_costs
        super().merge(PPOBuffer_list)

    def _gae(self, rewards, critic_values, extra_critic_value, gamma, lm):
        # same backward pass as PPOBuffer.finish_episode
        # with params so can be reused for cost and reward
        segment_len = len(rewards)
        advantages = np.zeros(segment_len)
        returns = np.zeros(segment_len)
        critic_values = np.append(critic_values, extra_critic_value)

        gae = 0
        total_return = extra_critic_value

        for t in reversed(range(segment_len)):
            delta = rewards[t] + gamma * critic_values[t+1] - critic_values[t]
            gae = delta + lm * gamma * gae
            total_return = rewards[t] + gamma * total_return
            advantages[t] = gae
            returns[t] = total_return

        return advantages, returns

    def finish_episode(self, extra_critic_value, extra_cost_critic_value=0.0):
        segment_len = self.ptr - self.episode_start
        segment_slice = slice(self.episode_start, self.ptr)
        segment = self.buffer[segment_slice]

        rewards = np.array([e[2] for e in segment])
        costs = np.array([e[-2] for e in segment])

        advantages, returns = self._gae(
            rewards,
            np.array([e[4] for e in segment]),
            extra_critic_value,
            self.gamma,
            self.lm
        )
        cost_advantages, cost_returns = self._gae(
            costs,
            np.array([e[-1] for e in segment]),
            extra_cost_critic_value,
            self.cost_gamma,
            self.cost_lm
        )

        self.advantage_buffer[segment_slice] = advantages
        self.return_buffer[segment_slice] = returns
        self.cost_advantage_buffer[segment_slice] = cost_advantages
        self.cost_return_buffer[segment_slice] = cost_returns

        self.episode_stats.append((segment_len, float(rewards.sum())))
        self.episode_costs.append(float(costs.sum()))
        self.episode_start = self.ptr

    def cost_rate(self):
        total_steps = sum(length for length, _ in self.episode_stats)
        if total_steps == 0:
            return 0.0
        return sum(self.episode_costs) / total_steps

    def episode_cost_mean(self):
        if not self.episode_costs:
            return 0.0
        return float(np.mean(self.episode_costs))

    def batch_tensors(self):
        # scaled by its std but not centered, as in the reference implementation
        # see : https://github.com/HaozheTian/Torch-PPO-Lagrangian
        cost_advantages = self.cost_advantage_buffer / (self.cost_advantage_buffer.std() + 1e-8)

        return super().batch_tensors() + (
            torch.tensor(cost_advantages, dtype=torch.float32).to(self.device),
            torch.tensor(self.cost_return_buffer, dtype=torch.float32).to(self.device)
        )
