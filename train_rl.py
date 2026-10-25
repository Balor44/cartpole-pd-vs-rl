import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from pd_controller import run_episode

env = gym.make("CartPole-v1")
model = PPO("MlpPolicy", env, verbose=0, seed=0, device="cpu")
model.learn(total_timesteps=50000)
model.save("ppo_cartpole")

def rl_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

scores = [run_episode(env, rl_policy) for _ in range(20)]
print("RL average acore over 20 episodes:", np.mean(scores))