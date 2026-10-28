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

def make_policy(model):
    return lambda obs: int(model.predict(obs, deterministic=True)[0])

def noisy(policy, sigma):
    return lambda obs: policy(obs + np.random.normal(0, sigma, size=4))

eval_env = gym.make("CartPole-v1")
configs = [("clean", 0), ("noisy", 1), ("noisy", 2)]

for kind, seed in configs:
    env = gym.make("CartPole-v1")
    if kind == "noisy":
        env = NoisyObs(env)
    model = PPO("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    model.learn(total_timesteps=100000)
    model.save(f"ppo_{kind}_100k_seed{seed}")
    policy = make_policy(model)
    for s in [0.2, 0.3, 0.4]:
        scores = [run_episode(eval_env, noisy(policy, s)) for _ in range(50)]
        print(f"{kind} RL, seed {seed}, noise {s}: {np.mean(scores):.1f}", flush=True)