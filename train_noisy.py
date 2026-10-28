import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from pd_controller import run_episode

class NoisyObs(gym.ObservationWrapper):
    def __init__(self, env, max_sigma=0.4):
        super().__init__(env)
        self.max_sigma = max_sigma
        self.sigma = 0.0

    def reset(self, **kwargs):
        self.sigma = np.random.uniform(0, self.max_sigma)
        return super().reset(**kwargs)

    def observation(self, obs):
        return (obs + np.random.normal(0, self.sigma, size=4)).astype(np.float32)

train_env = NoisyObs(gym.make("CartPole-v1"))
model = PPO("MlpPolicy", train_env, verbose=0, seed=0, device="cpu")
model.learn(total_timesteps=100000)
model.save("ppo_noisy")

def rl_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

def noisy(policy, sigma):
    return lambda obs: policy(obs + np.random.normal(0, sigma, size=4))

env = gym.make("CartPole-v1")
for s in [0.05, 0.1, 0.2, 0.3, 0.4]:
    scores = [run_episode(env, noisy(rl_policy, s)) for _ in range(50)]
    print(f"noise {s}: noise trained RL = {np.mean(scores):.1f}")