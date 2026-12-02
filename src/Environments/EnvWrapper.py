import gymnasium as gym

class EnvWrapper(gym.Wrapper):
    def __init__(self, env, success_condition=None, cost_condition=None):
        super().__init__(env)
        self.success_condition = success_condition if success_condition is not None else EnvWrapper.default_success
        # self.cost_condition = EnvWrapper.resolve_cost(cost_condition)

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        info["success"] = bool(self.success_condition(obs, reward, term, trunc, info))
        # a constrained env reports its own cost from _info, don't overwrite it
        info.setdefault("cost", 0.0)
        return obs, reward, term, trunc, info

    @staticmethod
    def default_success(obs, reward, term, trunc, info):
        return trunc

    # @staticmethod
    # def no_cost(env, obs, reward, term, trunc, info):
    #     return 0.0

    # @staticmethod
    # def crash_cost(env, obs, reward, term, trunc, info):
    #     """Safety as the constraint: 1 on a crash. Pairs with a speed reward."""
    #     # TODO(lagrangian)
    #     raise NotImplementedError

    # @staticmethod
    # def speed_deficit_cost(env, obs, reward, term, trunc, info):
    #     """Speed as the constraint: max(0, speed_min - speed), so a lower bound on speed
    #     becomes an upper bound on a non-negative cost. Needs speed_min, which is why the
    #     cost conditions take the wrapper as first argument."""
    #     # TODO(lagrangian)
    #     raise NotImplementedError

    # COST_CONDITIONS = {
    #     "none": "no_cost",
    #     "crash": "crash_cost",
    #     "speed_deficit": "speed_deficit_cost",
    # }

    # @staticmethod
    # def resolve_cost(cost_condition):
    #     """Accepts a name (picklable, so the parallel collector can pass it to workers)
    #     or a callable. None means no constraint, so the plain trainers are unaffected."""
    #     if cost_condition is None:
    #         return EnvWrapper.no_cost
    #     if callable(cost_condition):
    #         return cost_condition
    #     if cost_condition not in EnvWrapper.COST_CONDITIONS:
    #         raise ValueError(f"Unknown cost condition: {cost_condition}")
    #     return getattr(EnvWrapper, EnvWrapper.COST_CONDITIONS[cost_condition])
