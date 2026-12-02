from abc import ABC, abstractmethod

import numpy as np

class Adversarial(ABC):
    @abstractmethod
    def __init__(self, policy, attack_bound: float, env=None):
        self.attack_bound = attack_bound
        # currently only supports custom implementation of policy
        self.policy = policy
        # environment the perturbed observations come from, used for the feature ranges
        self.env = env
        self.scale = None

    @abstractmethod
    def disrupt(self, state):
        pass

    @staticmethod
    def feature_scale_of(env):
        # Calculate Half-range of every observation feature
        # to scale the attack_bound with it
        # that makes the bound a fraction of the
        # range of each feature instead of an absolute value shared by features
        # living on different scales.
        observation = env.unwrapped.observation_type
        if not hasattr(observation, "features"):
            # observations without a feature axis (ex: time to collision)
            # live in a bounded space instead, so the half-range of every element of
            # the observation is read directly from it
            space = env.observation_space
            if np.all(np.isfinite(space.low)) and np.all(np.isfinite(space.high)):
                return ((space.high - space.low) / 2).astype(np.float32)
            return np.float32(1.0)
        # the environment normalizes every feature of features_range to [-1, 1],
        # so their half-range is 1. The others keep their own values: "presence"
        # is a flag in [0, 1], so its half-range is 0.5
        return np.array([1.0 if feature in observation.features_range else 0.0
                         for feature in observation.features], dtype=np.float32)

    def feature_scale(self):
        if self.scale is None:
            self.scale = Adversarial.feature_scale_of(self.env)
        return self.scale
