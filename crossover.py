import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from pd_controller import pd_policy, run_episode

model = PPO.load("ppo_cartpole", device="cpu")

def rl_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

def noisy(policy, sigma):
    return lambda obs: policy(obs + np.random.normal(0, sigma, size=4))

env = gym.make("CartPole-v1")

for sigma in [0.15, 0.2, 0.25, 0.3, 0.35]:
    pd = np.mean([run_episode(env, noisy(pd_policy, sigma)) for _ in range(50)])
    rl = np.mean([run_episode(env, noisy(rl_policy, sigma)) for _ in range(50)])
    print(f"noise {sigma}: PD = {pd:.1f}, RL = {rl:.1f}")