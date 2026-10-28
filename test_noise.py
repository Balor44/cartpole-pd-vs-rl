import gymnasium as gym
import numpy as np
from noise_estimator import NoiseEstimator
from pd_controller import pd_policy

env = gym.make("CartPole-v1")
est = NoiseEstimator(window=25)

for sigma in [0.0, 0.05, 0.1, 0.2, 0.4]:
    finals = []
    for ep in range(30):
        obs, _ = env.reset()
        est.reset()
        done = False
        last = None
        while not done:
            noisy = obs + np.random.normal(0, sigma, size=4)
            est.update(noisy)
            e = est.estimate()
            if e is not None:
                last = e
            obs, _, terminated, truncated, _ = env.step(pd_policy(noisy))
            done = terminated or truncated
        if last is not None:
            finals.append(last)
    print(f"true noise {sigma}: estimated {np.mean(finals):.3f} (spread {np.std(finals):.3f})")