import numpy as np

TAU = 0.02  # CartPole time step


class NoiseEstimator:
    def __init__(self, window=25):
        self.window = window
        self.reset()

    def reset(self):
        self.prev = None
        self.residuals = []

    def update(self, obs):
        if self.prev is not None:
            r_x = (obs[0] - self.prev[0]) - TAU * self.prev[1]
            r_th = (obs[2] - self.prev[2]) - TAU * self.prev[3]
            self.residuals.append(r_x)
            self.residuals.append(r_th)
            self.residuals = self.residuals[-2 * self.window:]
        self.prev = np.array(obs, dtype=float)

    def estimate(self):
        if len(self.residuals) < 10:
            return None
        return float(np.sqrt(np.mean(np.square(self.residuals)) / 2))