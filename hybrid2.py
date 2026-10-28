import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from pd_controller import pd_policy
from noise_estimator import NoiseEstimator

model = PPO.load("ppo_cartpole", device="cpu")

def rl_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

class HybridPolicy:
    def __init__(self, threshold=0.22, warmup="rl"):
        self.threshold = threshold
        self.warmup = warmup
        self.estimator = NoiseEstimator(window=25)

    def reset(self):
        self.estimator.reset()

    def __call__(self, obs):
        self.estimator.update(obs)
        sigma = self.estimator.estimate()
        if sigma is None:
            return pd_policy(obs) if self.warmup == "pd" else rl_policy(obs)
        return rl_policy(obs) if sigma < self.threshold else pd_policy(obs)

def run_noisy(env, policy, sigma):
    obs, _ = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    total, done = 0, False
    while not done:
        noisy_obs = obs + np.random.normal(0, sigma, size=4)
        obs, reward, terminated, truncated, _ = env.step(policy(noisy_obs))
        total += reward
        done = terminated or truncated
    return total

env = gym.make("CartPole-v1")
controllers = {
    "PD": pd_policy,
    "Hybrid (RL warmup)": HybridPolicy(warmup="rl"),
    "Hybrid (PD warmup)": HybridPolicy(warmup="pd"),
}

for s in [0.2, 0.3, 0.4]:
    line = f"noise {s}:"
    for name, policy in controllers.items():
        scores = [run_noisy(env, policy, s) for _ in range(100)]
        line += f" {name} = {np.mean(scores):.1f} (+/- {np.std(scores) / 10:.1f}),"
    print(line.rstrip(","))