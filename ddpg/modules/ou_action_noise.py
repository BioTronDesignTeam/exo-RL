import numpy as np

# Smooth noise added to actions during training to explore slightly different other actions
# this noise is added
class OUActionNoise:
    def __init__(self, mean, std_dev=0.15, theta=0.2, dt=1e-2, x_init=None):
        # the center value around which noise fluctuates
        self.mean = mean 
        self.std_dev = std_dev
        # how strongly the noise reverts to the mean. higher theta makes noise return to mean faster
        self.theta = theta 
        self.dt = dt
        self.x_init = x_init
        self.reset()

    def __call__(self):
        # OU Noise update formula
        x = (self.x_prev + self.theta * (self.mean - self.x_prev) * self.dt
            + self.std_dev * np.sqrt(self.dt) * np.random.normal(size=self.mean.shape))
        self.x_prev = x
        return x
    
    # reset the noise process to the initial state
    # called at the start of each episode to reset the noise 
    # episode = one complete loop of the agent interacting with the environment (from start to finish)
    def reset(self):
        if (self.x_init is not None):
            self.x_prev = self.x_init
        else:
            self.x_prev = np.zeros_like(self.mean)