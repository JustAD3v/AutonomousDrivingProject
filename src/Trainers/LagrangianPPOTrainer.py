import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import highway_env
import numpy as np
from concurrent.futures import ProcessPoolExecutor

from Trainers.TrainConfig import TrainConfig
from Trainers.PPOBufferLagrangian import PPOBufferLagrangian
from Trainers.TrainResult import TrainResult
from Utils.Timer import Timer
from Utils.EnvFactory import EnvFactory

_worker_env = None

def init_collector_worker():
    # Workers only run single-state inference
    # by default pytorch creates multithreads to run calculations
    # and divide the work
    # but here the work down is too small so the thread spawning overhead
    # is bigger than its benefit
    # so restrict it to only one thread
    torch.set_num_threads(1)

def get_worker_env(env_name, env_config):
    # Workers are reused across iterations, so the env is built once per process
    # so cache the env to not create it at every call
    global _worker_env
    if _worker_env is None:
        _worker_env = EnvFactory.make(env_name, env_config)
    return _worker_env

def collector_worker(env_name, env_config, buffer_size, policy, device, critic_network,
                     cost_critic_network, gamma, ppo_lm, cost_gamma, cost_lm, seed=None):
    env = get_worker_env(env_name, env_config)
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    # seeding the reset is enough, the following resets continue the same random stream
    state, _ = env.reset(seed=seed)
    buffer = PPOBufferLagrangian(buffer_size, device, gamma, ppo_lm, cost_gamma, cost_lm)
    for _ in range(buffer_size):
        action, log_action_prob = policy.predict(state, device=device)
        next_state, reward, term, trunc, info = env.step(policy.to_env_action(action))
        cost = info.get("cost", 0)
        state_flat = np.asarray(state, dtype=np.float32).flatten()
        with torch.no_grad():
            state_tensor = torch.as_tensor(
                state_flat,
                dtype=torch.float32,
                device=device
            )
            critic_value = critic_network(state_tensor).item()
            cost_critic_value = cost_critic_network(state_tensor).item()
        # Store a detached scalar old log probability.
        if torch.is_tensor(log_action_prob):
            log_action_prob = log_action_prob.detach().item()
        buffer.push((
            state_flat,
            action,
            reward,
            log_action_prob,
            critic_value,
            cost,
            cost_critic_value
        ))
        end = term | trunc | buffer.full
        if end:
            if term:
                extra_critic_value = 0.0
                extra_cost_critic_value = 0.0
            else:
                next_state_array = np.asarray(next_state, dtype=np.float32).flatten()
                with torch.no_grad():
                    next_state_tensor = torch.as_tensor(
                        next_state_array,
                        dtype=torch.float32,
                        device=device
                    )
                    extra_critic_value = critic_network(next_state_tensor).item()
                    extra_cost_critic_value = cost_critic_network(next_state_tensor).item()
            buffer.finish_episode(extra_critic_value, extra_cost_critic_value)
            # Reset the environment only if the episode ended.
            if term or trunc:
                state, _ = env.reset()
            else:
                # The buffer is full, but the episode may continue.
                state = next_state
        else:
            state = next_state
    return buffer

class LagrangianPPOTrainer:
    """PPO-Lagrangian (Ray et al. 2019), the constrained core of arXiv:2210.07573.

    Standalone copy of PPOTrainer: solves  max J^R  s.t.  J^C <= cost_limit
    with  L = J^R - lambda * (J^C - d)  and  lambda <- [lambda - eta * (J^C - d)]_+.
    """

    def __init__(self,
                 config: TrainConfig,
                 actor_network: nn.Module,
                 critic_network: nn.Module,
                 cost_critic_network: nn.Module,
                 policy,
                 env_name = "highway-fast-v0",
                 env_config = None,
                 env = None,
                 use_gpu = False):

        self.timer = Timer()

        if env is not None:
            self.env = env
        else:
            self.env = EnvFactory.make(env_name, env_config)

        self.env_name = env_name
        # parallel workers build their own env, they must use the same config (e.g. action type)
        self.env_config = env_config if env_config is not None else self.env.unwrapped.config

        self.config = config
        self.policy = policy
        self.clip_epsilon = self.config.ppo_clip_epsilon
        self.actor_update_steps = self.config.ppo_actor_update_steps
        self.critic_update_steps = self.config.ppo_critic_update_steps
        self.actor_network = actor_network
        self.critic_network = critic_network
        self.cost_critic_network = cost_critic_network
        self.device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")
        self.buffer = PPOBufferLagrangian(self.config.buffer_size,
                                          self.device,
                                          self.config.gamma,
                                          self.config.ppo_lm,
                                          self.config.cost_gamma,
                                          self.config.cost_lm)
        self.lagrange = self.config.lagrange_init
        self.record = TrainResult(self.config.iterations, self.config.log_freq, name="Lagrangian PPO training", config=self.config, timer=self.timer)

        # created on the first parallel collection and kept for the whole training
        self.executor = None
        self.nworkers = 1

    @Timer.measure("Optimization duration")
    def optimize_model(self, loss, model):
       model.optimizer.zero_grad()
       loss.backward()
       
       torch.nn.utils.clip_grad_norm_(
         model.parameters(),
         max_norm=self.config.max_grad_norm
       )
       model.optimizer.step()

    def rounded_nworkers(self):
        if self.config.buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        if self.config.ppo_nworkers < 1:
            raise ValueError("max_workers must be at least 1")
        for nworkers in range(min(self.config.buffer_size, self.config.ppo_nworkers), 0, -1):
            if self.config.buffer_size % nworkers == 0:
                return nworkers
        return 1

    def worker_seed(self, iteration, worker):
        if self.config.seed is None:
            return None
        # a distinct seed per worker and per iteration, so workers don't collect the same rollout
        return self.config.seed + iteration * self.nworkers + worker

    @Timer.measure("Prediction calculation")
    def _predict(self, state):
        return self.policy.predict(state, device=self.device)

    @Timer.measure("Environment processing")
    def _environment_step(self, action):
        return self.env.step(self.policy.to_env_action(action))
    
    @Timer.measure("Sample collection")
    def _collect_samples(self, parallel, iteration):
        if parallel:
            if self.executor is None:
                print("using parallel !")
                self.nworkers = self.rounded_nworkers()
                self.executor = ProcessPoolExecutor(max_workers=self.nworkers,
                                                    initializer=init_collector_worker)
            buff_size = self.config.buffer_size // self.nworkers
            # the networks are serialized on every submit, so workers always
            # collect with the current parameters
            futures = [self.executor.submit(collector_worker,
                                     self.env_name,
                                     self.env_config,
                                     buff_size,
                                     self.policy,
                                     self.device,
                                     self.critic_network,
                                     self.cost_critic_network,
                                     self.config.gamma,
                                     self.config.ppo_lm,
                                     self.config.cost_gamma,
                                     self.config.cost_lm,
                                     self.worker_seed(iteration, worker))
                        for worker in range(self.nworkers)
                    ]
            res = [f.result() for f in futures]
            self.buffer.merge(res)
        else:
            state, _ = self.env.reset(seed=self.worker_seed(iteration, 0))

            for _ in range(self.config.buffer_size):
                # ========= SAMPLE COLLECTION =============
                action, log_action_prob = self._predict(state)
                next_state, reward, term, trunc, info = self._environment_step(action)
                cost = info.get("cost", 0)
                state_flat = np.asarray(state, dtype=np.float32).flatten()
                with torch.no_grad():
                    state_tensor = torch.as_tensor(
                        state_flat,
                        dtype=torch.float32,
                        device=self.device
                    )
                    critic_value = self.critic_network(state_tensor).item()
                    cost_critic_value = self.cost_critic_network(state_tensor).item()

                # Store a detached scalar old log probability.
                if torch.is_tensor(log_action_prob):
                    log_action_prob = log_action_prob.detach().item()
                
                self.buffer.push((
                    state_flat,
                    action,
                    reward,
                    log_action_prob,
                    critic_value,
                    cost,
                    cost_critic_value
                ))

                end = term | trunc | self.buffer.full
                if end:
                    if term:
                        extra_critic_value = 0.0
                        extra_cost_critic_value = 0.0
                    else:
                        next_state_array = np.asarray(next_state, dtype=np.float32).flatten()
                        with torch.no_grad():
                            next_state_tensor = torch.as_tensor(
                                next_state_array,
                                dtype=torch.float32,
                                device=self.device
                            )
                            extra_critic_value = self.critic_network(next_state_tensor).item()
                            extra_cost_critic_value = self.cost_critic_network(next_state_tensor).item()

                    self.buffer.finish_episode(extra_critic_value, extra_cost_critic_value)
                    
                    # Reset the environment only if the episode ended.
                    if term or trunc:
                        state, _ = self.env.reset()
                    else:
                        # The buffer is full, but the episode may continue.
                        state = next_state
                else:
                    state = next_state

    @Timer.measure("Training duration")
    def _train(self):
        print("[+] === Training starts ===")
        iteration = 0

        while iteration < self.config.iterations:
            # ============ COLLECT SAMPLES INTO BATCHES =========
            self._collect_samples(self.config.parallel, iteration)
            self.record.add_episodes(self.buffer.episode_stats, iteration=iteration)

            # ============ UPDATE THE MULTIPLIER ========
            # once per iteration, so lambda is fixed during the policy update
            cost_estimation = self.buffer.cost_rate()
            self.lagrange = max(0, self.lagrange + self.config.lagrange_lr * (cost_estimation - self.config.cost_limit))
            # clamp to avoid to big lagrange
            self.lagrange = min(self.lagrange, self.config.lagrange_max)

            # ============ GET BATCH =====================
            for _ in range(self.config.ppo_update_epochs):
                # reshuffled on every epoch so the same partition is not reused
                minibatches = self.buffer.get_batch(self.config.ppo_minibatch_size)
                for minibatch in minibatches:
                    states, actions, old_log_probs, advantages, returns, cost_advantages, cost_returns = minibatch
                    states = states.float()
                    actions = actions.float() if actions.is_floating_point() else actions.long()
                    old_log_probs = old_log_probs.float().detach()
                    advantages = advantages.float()
                    returns = returns.float()
                    cost_advantages = cost_advantages.float()
                    cost_returns = cost_returns.float()

                # ============ OPTIMIZE CRITIC ===============
                    critic_values = self.critic_network(states).squeeze(-1)

                    loss = self.critic_network.loss_fn(critic_values, returns)
                    self.optimize_model(loss, self.critic_network)

                # ============ OPTIMIZE COST CRITIC =========
                    cost_critic_values = self.cost_critic_network(states).squeeze(-1)

                    loss = self.cost_critic_network.loss_fn(cost_critic_values, cost_returns)
                    self.optimize_model(loss, self.cost_critic_network)

                # ============ OPTIMIZE ACTOR =================
                    distribution = self.actor_network.distribution(states)
                    entropy = distribution.entropy()
                    current_log_probs = distribution.log_prob(actions)

                    ratio = torch.exp(current_log_probs - old_log_probs)

                    clipped_ratio = torch.clamp(
                        ratio,
                        1.0 - self.clip_epsilon,
                        1.0 + self.clip_epsilon
                    )

                    unclipped_objective = ratio * advantages
                    clipped_objective = clipped_ratio * advantages

                    loss = -torch.minimum(unclipped_objective,clipped_objective).mean()

                    cost_objective = ratio * cost_advantages
                    loss += self.lagrange * cost_objective.mean() #add because the cost makes the loss bigger 
                    # rescale to avoid the loss over growing when lambda grows
                    loss = loss / (1 + self.lagrange)  

                    # add entropy to favor exploration
                    entropyloss = -torch.mean(entropy)
                    loss += self.config.ent_coef * entropyloss
                    
                    self.optimize_model(loss, self.actor_network)
            
            self.buffer.reset()
            iteration += 1
            self.record.report_iteration(iteration)
    
    def learn(self) -> TrainResult:
        self.timer.reset()
        try:
            self._train()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None
        self.record.report_final()
        self.timer.report()
        return self.record
