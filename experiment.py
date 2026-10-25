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

def make_env(masspole=0.1):
    env = gym.make("CartPole-v1")
    e = env.unwrapped
    e.masspole = masspole
    e.total_mass = e.masspole + e.masscart
    e.polemass_length = e.masspole * e.length
    return env

masses = [0.05, 0.1, 0.2, 0.5, 1.0]
results = {"PD": [], "RL": []}

for m in masses:
    env = make_env(masspole=m)
    pd_score = np.mean([run_episode(env, pd_policy) for _ in range(20)])
    rl_score = np.mean([run_episode(env, rl_policy) for _ in range(20)])
    results["PD"].append(pd_score)
    results["RL"].append(rl_score)
    print(f"pole mass {m}: PD = {pd_score:.1f}, RL = {rl_score:.1f}")

plt.plot(masses, results["PD"], marker="o", label="PD controller")
plt.plot(masses, results["RL"], marker="o", label="RL agent (PPO)")
plt.xlabel("Pole mass")
plt.ylabel("Average score (max 500)")
plt.title("Controller robustness to pole mass")
plt.legend()
plt.savefig("robustness.png", dpi=150)
print("Saved robustness.png")