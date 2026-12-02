import numpy as np
import gymnasium as gym

from highway_env.vehicle.controller import ControlledVehicle
from highway_env.envs.common.action import Action
from highway_env import utils

from Environments.CustomHighwayEnv import CustomHighwayEnv

class ConstrainedHighwayEnv(CustomHighwayEnv):

    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update({
            "cost_type": "speed_deficit",
            "cost_speed_min": 23.0,
        })
        return config

    def _rewards(self, action: Action) -> dict[str, float]:
        neighbours = self.road.network.all_side_lanes(self.vehicle.lane_index)
        lane = (
            self.vehicle.target_lane_index[2]
            if isinstance(self.vehicle, ControlledVehicle)
            else self.vehicle.lane_index[2]
        )
        # Use forward speed rather than speed, see https://github.com/Farama-Foundation/HighwayEnv/issues/268
        forward_speed = self.vehicle.speed * np.cos(self.vehicle.heading)
        scaled_speed = utils.lmap(
            forward_speed, self.config["reward_speed_range"], [0, 1]
        )
        return {
            "collision_reward": 0, #float(self.vehicle.crashed),
            "right_lane_reward": lane / max(len(neighbours) - 1, 1),
            "high_speed_reward": np.clip(scaled_speed, 0, 1),
            # "high_speed_reward": 0, # don't include high speed reward, it's the constraint
            "on_road_reward": float(self.vehicle.on_road),
        }

    def _cost(self, action):
        cost_type = self.config["cost_type"]
        if cost_type == "crash":
            return self._crash_cost(action)
        if cost_type == "speed_deficit":
            return self._speed_deficit_cost(action)
        raise ValueError(f"Unknown cost_type: {cost_type}")

    def _crash_cost(self, action):
        """Safety as the constraint: 1 on a crash, 0 otherwise."""
        return float(self.vehicle.crashed)

    def _speed_deficit_cost(self, action):
        forward_speed = self.vehicle.speed * np.cos(self.vehicle.heading)
        return max(0.0, self.config["cost_speed_min"] - forward_speed)

    def _info(self, obs, action):
        # inject cost in the info
        info = super()._info(obs, action)
        info["cost"] = float(self._cost(action))
        return info

# Register our environment
if "constrained-highway-v0" not in gym.registry:
    gym.register(id="constrained-highway-v0", entry_point=ConstrainedHighwayEnv)
