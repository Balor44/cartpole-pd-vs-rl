import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from pd_controller import pd_policy, run_episode

model = PPO.load("ppo_noisy", device="cpu")

def rl_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

def noisy(policy, sigma):
    return lambda obs: policy(obs + np.random.normal(0, sigma, size=4))

env = gym.make("CartPole-v1")
for s in [0.4, 0.5, 0.6, 0.8]:
    pd = np.mean([run_episode(env, noisy(pd_policy, s)) for _ in range(50)])
    rl = np.mean([run_episode(env, noisy(rl_policy, s)) for _ in range(50)])
    print(f"noise {s}: PD = {pd:.1f}, noise trained RL = {rl:.1f}")