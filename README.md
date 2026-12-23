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

## Extension: non-Gaussian noise, Kalman filter, safety shield

Real sensors are rarely Gaussian. I extended the study to Laplace,
Student-t (df=3) and outlier-contamination noise (10% of readings at
3x scale, the rest at 1/3 scale), all matched to the same variance
sigma^2 as the Gaussian case, so only the shape of the noise changes.
I also added two estimator-based controllers using the same PD law
(kp 1.0, kd 0.5): PD on a Kalman-filter estimate (two decoupled
kinematic filters, fixed assumed measurement sigma 0.1, not told the
true noise level), and PD + Kalman + a safety shield that rejects a
measurement whose normalised innovation squared exceeds 100 and falls
back to the filter prediction for that step, with covariance inflation
and a cap of 3 consecutive rejections so the gate cannot lock out.
200 paired episodes per cell (20 seeds x 10). Maximum score 500.
This extension was run on a clean-room reimplementation of the
CartPole-v1 dynamics; its Gaussian PD scores (376, 288, 215, 142 at
sigma 0.1-0.4) match the original study (370, 275, 208, 135). No PPO
model was loaded for this extension, so no PPO numbers are reported
for the new noise types.

Mean scores at sigma = 0.4 (SEM about 6-9 points):

| Noise | PD raw | PD + Kalman | PD + Kalman + shield |
|---|---|---|---|
| Gaussian | 142 | 213 | 187 |
| Laplace | 165 | 222 | 207 |
| Student-t | 214 | 241 | 236 |
| Outlier | 294 | 257 | 307 |

Findings:
1. The Kalman filter helps a lot under smooth heavy tails: at
   sigma 0.4 it lifts PD from 142 to 213 (Gaussian), 165 to 222
   (Laplace) and 214 to 241 (Student-t).
2. The same filter hurts under outlier contamination (294 raw vs
   257 filtered at sigma 0.4; 340 vs 289 at sigma 0.3), because a
   spike that enters the estimate persists for several steps, while
   raw PD forgets it immediately.
3. The shield fixes most of that: under outliers at sigma 0.4 it
   recovers to 307, above both raw PD (294) and the unshielded
   filter (257), activating on 11.1% of steps. At sigma 0.3 it
   recovers part-way (315 vs 289 filtered, still below 340 raw).
4. The shield is not free: under Gaussian and Laplace noise at
   sigma 0.4 it rejects some large but genuine innovations and
   scores below the unshielded filter (187 vs 213; 207 vs 222).
   A naive textbook NIS threshold (9.21) was far worse, rejecting
   32% of steps at Gaussian sigma 0.1 and collapsing control,
   because the assumed measurement variance understates the true
   innovation variance at high noise.
5. At equal variance, outlier noise is the easiest for raw PD
   (most readings are cleaner than Gaussian; only 10% spike), while
   Gaussian noise is the hardest. Distribution shape matters as
   much as noise power.

Limitations: simulation only; the shield threshold was tuned on a
subset of the evaluation seeds, so shield scores carry mild
tuning-on-test optimism; the filter is kinematic (it ignores the
known control input and pole dynamics); noise is independent across
sensors and time, with no bias, drift or dropout.

Code and data: `extension/cps_extension.py`, `extension/results.csv`, `extension/results.txt`. Run with `python3 extension/cps_extension.py` (numpy and matplotlib only).

![Mean score by noise type and sigma](extension/scores_by_noise.svg)

![Safety-shield activation rates](extension/shield_activations.svg)


## Related reading
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017). The PPO algorithm used for both the clean and noise-trained agents here.
- Tobin et al., [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907) (2017). Training across randomized conditions so the real world looks like another variation; my noise-trained agent is a small version of this idea, randomizing sensor-noise strength instead of rendering.
- Pinto et al., [Robust Adversarial Reinforcement Learning](https://arxiv.org/abs/1703.02702v1) (2017). A stronger robustness route than random noise: train against a learned destabilizing adversary, inspired by H-infinity control. A natural next step beyond Gaussian noise training.
- Johannink et al., [Residual Reinforcement Learning for Robot Control](https://ar5iv.labs.arxiv.org/html/1812.03201) (2019). Conventional feedback control plus a learned residual, superposed. My hybrid switches between PD and PPO instead of superposing them, which raises the question of whether residual or switching is safer as sensing uncertainty grows.

These papers frame the questions this study only touches empirically: how much robustness comes from training distribution, how much from a classical controller in the loop, and where the crossover sits. I have not reproduced their methods or results.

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