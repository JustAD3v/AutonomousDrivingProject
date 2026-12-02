import numpy as np
from Adversarial.AbstractAdversarial import Adversarial

class RandomAdversarial(Adversarial):
    def __init__(self, policy, attack_bound=0.5, env=None):
        super().__init__(policy, attack_bound, env)
        self.steps = 0
        self.perturbations = None

    def disrupt(self, state):
        if self.steps % 15 == 0: 
            # each column of the observation is one feature, so the bound is scaled
            # by the range of that feature (see Adversarial.feature_scale)
            bound = self.attack_bound * self.feature_scale()
            self.perturbations = np.random.uniform(low=-bound, high=bound, size=state.shape)
        self.steps += 1;    
        return np.add(state, self.perturbations)
