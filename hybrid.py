import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from pd_controller import pd_policy
from noise_estimator import NoiseEstimator

model = PPO.load("ppo_cartpole", device="cpu")

def rl_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

class HybridPolicy:
    def __init__(self, threshold=0.22):
        self.threshold = threshold
        self.estimator = NoiseEstimator(window=25)

    def reset(self):
        self.estimator.reset()

    def __call__(self, obs):
        self.estimator.update(obs)
        sigma = self.estimator.estimate()
        if sigma is None or sigma < self.threshold:
            return rl_policy(obs)
        return pd_policy(obs)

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
sigmas = [0.05, 0.1, 0.2, 0.3, 0.4]
controllers = {"PD": pd_policy, "RL": rl_policy, "Hybrid": HybridPolicy()}
results = {name: [] for name in controllers}

for s in sigmas:
    line = f"noise {s}:"
    for name, policy in controllers.items():
        score = np.mean([run_noisy(env, policy, s) for _ in range(50)])
        results[name].append(score)
        line += f" {name} = {score:.1f},"
    print(line.rstrip(","))

for name, scores in results.items():
    plt.plot(sigmas, scores, marker="o", label=name)
plt.xlabel("Sensor noise (std dev)")
plt.ylabel("Average score (max 500)")
plt.title("PD vs RL vs Hybrid under sensor noise")
plt.legend()
plt.savefig("hybrid_results.png", dpi=150)
print("Saved hybrid_results.png")