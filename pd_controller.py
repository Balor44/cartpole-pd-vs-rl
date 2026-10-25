import gymnasium as gym
import numpy as np

def pd_policy(obs, kp=1.0, kd=0.5):
    angle, angle_vel = obs[2], obs[3]
    u = kp * angle + kd * angle_vel
    return 1 if u > 0 else 0

def run_episode(env, policy, seed=None):
    obs, _ = env.reset(seed=seed)
    total, done = 0, False
    while not done:
        action = policy(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
    return total

if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    scores = [run_episode(env, pd_policy) for _ in range(20)]
    print("Average score over 20 episodes:", np.mean(scores))