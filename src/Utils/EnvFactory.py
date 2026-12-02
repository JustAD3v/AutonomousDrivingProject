import gymnasium as gym
import highway_env

from Environments.CustomHighwayEnv import CustomHighwayEnv
from Environments.ConstrainedHighwayEnv import ConstrainedHighwayEnv
from Environments.EnvWrapper import EnvWrapper
from types import MethodType

class EnvFactory:
    # two-way-v0 has no "duration" in its config: its episode length comes from
    # the TimeLimit wrapper registered with max_episode_steps=15, which is too low.
    TWO_WAY_MAX_EPISODE_STEPS = 20

    @staticmethod
    def create(config, render_mode=None):
        # env_name = "custom-highway-v0" if config.custom_env else config.env_name
        return EnvFactory.make(config.env_name, EnvFactory.env_config(config), render_mode)

    @staticmethod
    def make(env_name, env_config, render_mode=None):
        if env_name == "two-way-v0":
            env = gym.make(env_name, config=env_config, render_mode=render_mode, max_episode_steps=EnvFactory.TWO_WAY_MAX_EPISODE_STEPS)
        else:
            env = gym.make(env_name, config=env_config, render_mode=render_mode)
        return EnvFactory.wrap(env)

    @staticmethod
    def wrap(env):
        match env.spec.id:
            case "roundabout-v0":
                # The standard route targets the north exit ("nxs").
                # Reaching its exit lanes counts as completion; waiting for
                # the time limit on the approach or circle does not.
                success_condition = lambda *_: (
                    env.unwrapped.vehicle.lane_index[:2]
                    in (("nx", "nxs"), ("nxs", "nxr"))
                    and env.unwrapped.vehicle.on_road
                    and not env.unwrapped.vehicle.crashed
                )
            case "merge-v1":
                success_condition = lambda *_: (
                    env.unwrapped.vehicle.position[0] > 370
                    and not env.unwrapped.vehicle.crashed
                )
            case "exit-v1":
                success_condition = lambda obs, reward, term, trunc, info: (
                    info.get("is_success", False)
                    and not env.unwrapped.vehicle.crashed
                )
            case "intersection-v0":
                success_condition = lambda *_: (
                    env.unwrapped.has_arrived(env.unwrapped.vehicle)
                    and not env.unwrapped.vehicle.crashed
                )
            case _:
                success_condition = EnvWrapper.default_success
        return EnvWrapper(env, success_condition)

    @staticmethod
    def env_config(config):
        env_config = dict(config.env_config) if config.env_config is not None else {}
        if config.ppo_continuous:
            # keep the rest of the environment settings
            # only change the action type and offroad_terminal
            env_config.setdefault("action", {"type": "ContinuousAction"})
            env_config.setdefault("offroad_terminal", True)
        return env_config or None
