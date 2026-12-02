import torch
import random
import numpy as np

class TrainerWrapper:      #did we remove callback=None by accident?
    def __init__(self, trainer, trainer_type="dqn", config=None, seed=random.randint(0, 2**32 - 1), callback=None):
        self.trainer = trainer
        self.trainer_type = trainer_type
        self.config = config
        self.callback = callback
        self.set_seed(seed)

    def learn(self):
        match self.trainer_type:
            case "sb3_dqn":
                self.trainer.learn(total_timesteps=self.config.iterations, callback=self.callback)
                return None
                #case for sb3-ppo added here
            case "sb3-ppo":
                self.trainer.learn(total_timesteps=self.config.total_timesteps)
                return None
                #It gave errior when having parameter for this function so i removed it, maybe readd idk i could misundertand something. Dont know what happened
            #case "ppo":
                #self.trainer.learn(total_timesteps=self.config.total_timesteps)
            case _:
                return self.trainer.learn()

    def save(self, path):
        match self.trainer_type:
            case "dqn":
                torch.save(self.trainer.target_net.state_dict(), path)
            case "wocar_dqn":
                torch.save(self.trainer.robust_net.state_dict(), path)
            case "ppo" | "lagrangian_ppo":
                torch.save(self.trainer.actor_network.state_dict(), path)
            case "wocar_ppo":
                torch.save(self.trainer.robust_actor_network.state_dict(), path)
            case _:
                self.trainer.save(path)
        print(f"[+] Target network saved to file : {path}")
        if self.trainer_type in ("ppo", "wocar_ppo", "lagrangian_ppo"):
            torch.save(self.trainer.critic_network.state_dict(), f"{path}_critic")
            print(f"[+] Critic network saved to file : {path}_critic")
        if self.trainer_type == "lagrangian_ppo":
            torch.save(self.trainer.cost_critic_network.state_dict(), f"{path}_cost_critic")
            print(f"[+] Cost critic network saved to file : {path}_cost_critic")


    def predict(self, state, deterministic=True):
        match self.trainer_type:
            case "sb3_dqn" | "sb3-ppo":
                return self.trainer.predict(state, deterministic=deterministic)
            case "ppo" | "wocar_ppo" | "lagrangian_ppo":
                action, _ = self.trainer.policy.predict(state, deterministic=deterministic)
                return self.trainer.policy.to_env_action(action)
            case _:
                return self.trainer.policy.predict(state, epsilon=0.0)

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)