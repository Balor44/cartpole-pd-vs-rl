# PD Controller vs Reinforcement Learning on a Simulated Cart Pole

## Problem
A cart must keep a pole balanced upright. I compared a hand designed PD controller with a PPO reinforcement learning agent, and tested how each one copes when conditions change: a heavier pole, a weaker motor, and noisy sensors.

## Method
Environment: Gymnasium CartPole-v1. The PD controller pushes the cart left or right based on pole angle and angular velocity (on/off output, because the environment only allows two actions). The RL agent is PPO from Stable Baselines3, trained for 50,000 steps on the default physics only. Each setting was tested over 20 to 100 episodes. The noise test used 100 episodes, and I trained three RL agents with different random seeds to check that results were not a one off.

## Results
Pole mass (0.05 to 1.0) and motor force (3 to 10): both controllers stayed near the maximum score of 500, so these changes did not separate them.

Sensor noise (added to every observation):

| Noise | PD | RL seed 0 | RL seed 1 | RL seed 2 |
|---|---|---|---|---|
| 0.05 | 430 | 500 | 500 | 500 |
| 0.1 | 369 | 500 | 500 | 500 |
| 0.2 | 282 | 379 | 215 | 308 |
| 0.4 | 146 | 88 | 68 | 73 |

At mild noise the RL agent was consistently better. At 0.2 the three seeds disagreed, so there is no clear winner. At 0.4 the PD controller was better than every RL seed.

## Limitations
The PD gains were not tuned. Only one RL algorithm and one training budget were tested. The noise was independent Gaussian noise on every observation, which is simpler than real sensor error. Everything is in simulation.

## How to run
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
python pd_controller.py
python train_rl.py
python experiment.py
python experiment2.py
python seed_check.py