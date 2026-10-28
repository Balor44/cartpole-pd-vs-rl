# Robustness of Reinforcement Learning Control to Sensor Noise (Cart Pole)

## Problem
Learned controllers can look perfect in simulation and still fail when sensors are noisy. I compared a hand designed PD controller with PPO reinforcement learning agents on Gymnasium CartPole-v1, testing changed physics (pole mass, motor strength) and Gaussian noise added to every sensor reading. The maximum score is 500.

## Methods
PD controller: pushes left or right based on pole angle and angular velocity (kp 1.0, kd 0.5, untuned).
Clean RL: PPO from Stable Baselines3 trained on noise free readings, 50,000 steps (3 seeds) and 100,000 steps (1 seed).
Noise trained RL: the same PPO trained for 100,000 steps with Gaussian noise of random strength (0 to 0.4) added to readings. 3 seeds.
Hybrid: a monitor estimates sensor noise from consecutive readings (the true state follows x[t+1] = x[t] + 0.02 x_dot[t], so mismatches reveal noise) and switches from clean RL to PD when the estimate passes 0.22. That switch point came from a measured crossover between PD and clean RL.
Every result is an average over 50 to 100 episodes. Repeated runs differ by roughly 10 to 20 points.

## Results
Physics changes (pole mass 0.05 to 1.0, motor force 3 to 10): PD and RL both stayed near 500. No meaningful difference.

Sensor noise (approximate average scores; ranges show different seeds or repeated runs):

| Noise | PD | Clean RL, 50k steps | Hybrid | Noise trained RL |
|---|---|---|---|---|
| 0.1 | 370 | 500 | 500 | 499 (1 seed) |
| 0.2 | 275 | 215 to 379 | 320 to 378 | 330 to 481 |
| 0.3 | 208 | 130 (1 seed) | 182 to 222 | 263 to 316 |
| 0.4 | 135 | 68 to 88 | 112 to 120 | 149 to 200 |

Clean RL trained for 100,000 steps (1 seed) scored 59, 45 and 33 at noise 0.2, 0.3 and 0.4.

Findings:
1. At mild noise (up to 0.1), clean RL beats PD (500 against about 370).
2. At higher noise, clean RL degrades faster than PD. Beyond about 0.25, PD is better.
3. The hybrid follows the better of the two at most levels, but ends slightly below PD at 0.4. I have not explained why.
4. Training with noise beat every other controller at every level tested. All three seeds beat PD at 0.2 and 0.3, and at 0.4 two clearly did while one was only marginally ahead.
5. This is not just extra training: a clean agent trained for the same 100,000 steps did far worse under noise.
6. Beyond the trained range (seed 0 only), the noise trained agent stayed about 30 percent ahead of PD at noise 0.5, 0.6 and 0.8 (132 vs 96, 97 vs 71, 67 vs 50), although both fail quickly at those levels.

## Limitations
Simulation only, on a simple task. The noise is independent Gaussian noise on every reading, which is simpler than real sensors. PD gains were not tuned, so PD may be understated. Seeds are few (3 for noise trained RL, 1 for the 100,000 step clean control), and averages carry a margin of roughly 10 to 15 points. The hybrid switch point was chosen using one clean agent. The beyond range test used one seed. I did not test noise that changes during an episode, other algorithms, or other tasks.

## Related reading
[Add one or two papers you have actually read, and one sentence on how they relate.]

## How to run
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
python pd_controller.py
python train_rl.py
python experiment.py
python experiment2.py
python seed_check.py
python test_noise.py
python crossover.py
python hybrid.py
python hybrid2.py
python train_noisy.py
python out_of_range.py
python controls.py