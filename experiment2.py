import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from pd_controller import pd_policy, run_episode

model = PPO.load("ppo_cartpole", device="cpu")

def rl_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

def noisy(policy, sigma):
    return lambda obs: policy(obs + np.random.normal(0, sigma, size=4))

def make_env(force_mag=10.0):
    env = gym.make("CartPole-v1")
    env.unwrapped.force_mag = force_mag
    return env

def average(env, policy, n=20):
    return np.mean([run_episode(env, policy) for _ in range(n)])

# Test 1: weaker motor (default force is 10)
forces = [10, 7, 5, 4, 3]
force_pd, force_rl = [], []
for f in forces:
    env = make_env(force_mag=f)
    force_pd.append(average(env, pd_policy))
    force_rl.append(average(env, rl_policy))
    print(f"motor force {f}: PD = {force_pd[-1]:.1f}, RL = {force_rl[-1]:.1f}")

# Test 2: noisy sensors
sigmas = [0.0, 0.05, 0.1, 0.2, 0.4]
noise_pd, noise_rl = [], []
env = make_env()
for s in sigmas:
    noise_pd.append(average(env, noisy(pd_policy, s), n=100))
    noise_rl.append(average(env, noisy(rl_policy, s), n=100))
    print(f"sensor noise {s}: PD = {noise_pd[-1]:.1f}, RL = {noise_rl[-1]:.1f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(forces, force_pd, marker="o", label="PD")
ax[0].plot(forces, force_rl, marker="o", label="RL (PPO)")
ax[0].set_xlabel("Motor force")
ax[0].set_ylabel("Average score (max 500)")
ax[0].set_title("Weaker motor")
ax[0].legend()
ax[1].plot(sigmas, noise_pd, marker="o", label="PD")
ax[1].plot(sigmas, noise_rl, marker="o", label="RL (PPO)")
ax[1].set_xlabel("Sensor noise (std dev)")
ax[1].set_title("Noisy sensors")
ax[1].legend()
plt.tight_layout()
plt.savefig("robustness2.png", dpi=150)
print("Saved robustness2.png")