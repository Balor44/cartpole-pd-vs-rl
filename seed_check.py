import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from pd_controller import run_episode

def noisy(policy, sigma):
    return lambda obs: policy(obs + np.random.normal(0, sigma, size=4))

env = gym.make("CartPole-v1")
sigmas = [0.05, 0.1, 0.2, 0.4]

for seed in [1, 2]:
    model = PPO("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    model.learn(total_timesteps=50000)

    def rl_policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    for s in sigmas:
        score = np.mean([run_episode(env, noisy(rl_policy, s)) for _ in range(50)])
        print(f"seed {seed}, noise {s}: RL = {score:.1f}")