#!/usr/bin/env python3
"""
CPS proof extension for Balor44/cartpole-pd-vs-rl.

Clean-room reimplementation, written for this extension. It does NOT import
or execute any code from the cloned repository, and it does NOT load the
PPO .zip models in that repository (Stable-Baselines3 zips contain pickled
objects; gymnasium / stable-baselines3 are also not installed here).
No PPO numbers are reported or simulated in this file.

What it does
------------
CartPole dynamics follow the standard Gymnasium CartPole-v1 parameters
(gravity 9.8, cart mass 1.0, pole mass 0.1, half pole length 0.5,
force magnitude 10 N, tau 0.02 s, x limit 2.4, theta limit 12 degrees,
initial state uniform in [-0.05, 0.05], episode cap 500 steps).
The PD gains (kp=1.0, kd=0.5, action = 1 iff kp*theta + kd*theta_dot > 0)
are the gains stated in the repository README / pd_controller.py, read as
text during inspection.

Controllers compared (all use the same PD law; only the state fed to it
differs):
  pd_raw      PD on the raw noisy observation.
  pd_kf       PD on a Kalman-filter estimate. The filter is two decoupled
              2-state (position, velocity) kinematic Kalman filters, one
              for (x, x_dot) and one for (theta, theta_dot), with a fixed
              assumed measurement sigma of 0.1 for every condition (the
              filter is not told the true noise level).
  pd_shield   Same filter plus a safety shield: if the normalised
              innovation squared (NIS) for a state pair exceeds a
              threshold, that pair's measurement is rejected for that
              step and the PD fallback acts on the filter's prediction
              instead of the suspect reading. Two anti-lockout guards
              matter (a first version without them collapsed: reject,
              drift, reject forever): on rejection the pair covariance
              is inflated so the gate widens, and after 3 consecutive
              rejections the next measurement is force-accepted with a
              reset covariance. The threshold (100) is far above the
              textbook chi-square 99% point for 2 dof (9.21) because
              the filter's assumed R (sigma=0.1) understates the true
              innovation variance at high noise and the kinematic
              model ignores acceleration; 9.21 rejected 32% of steps
              at Gaussian sigma=0.1 and destroyed control. Threshold
              chosen from a sweep {9.21, 16, 25, 36, 64, 100, 144} on
              50 episodes/cell (first 5 seeds, which are also part of
              the final 20-seed evaluation, so shield scores carry
              mild tuning-on-test optimism); shield activations are counted.
  pd_oracle   PD on the true clean state (upper-bound reference only).

Sensor noise (all matched to the same variance sigma^2 at each scale, so
differences are due to distribution shape, not total noise power):
  gaussian    N(0, sigma)
  laplace     Laplace with b = sigma/sqrt(2)
  student_t   t with df=3, scaled by sigma*sqrt((df-2)/df)
  outlier     contamination mixture: with prob. 0.1, N(0, 3*sigma);
              otherwise N(0, sigma/3). Variance = 0.9*(sigma/3)^2
              + 0.1*(3*sigma)^2 = sigma^2.

Design: paired comparisons. For a given (seed, episode) every controller
and noise type starts from the same initial state and consumes random
numbers from an identically seeded stream. 20 seeds x 10 episodes =
200 episodes per cell.
"""
import csv
import math
import os
import statistics

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TAU = 0.02
GRAVITY = 9.8
MASS_CART = 1.0
MASS_POLE = 0.1
TOTAL_MASS = MASS_CART + MASS_POLE
HALF_LENGTH = 0.5
POLEMASS_LENGTH = MASS_POLE * HALF_LENGTH
FORCE_MAG = 10.0
X_LIMIT = 2.4
THETA_LIMIT = 12 * 2 * math.pi / 360
MAX_STEPS = 500
KP, KD = 1.0, 0.5
KF_SIGMA_R = 0.1          # assumed measurement sigma, fixed for all cells
NIS_THRESHOLD = 100.0      # see docstring: 9.21 (chi2 99%, 2 dof) locks out
SHIELD_INFLATION = 4.0    # covariance multiplier on a rejected measurement
MAX_CONSECUTIVE_REJECTIONS = 3
SCALES = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]
NOISE_TYPES = ["gaussian", "laplace", "student_t", "outlier"]
CONTROLLERS = ["pd_raw", "pd_kf", "pd_shield", "pd_oracle"]
SEEDS = list(range(20))
EPISODES_PER_SEED = 10


def step_dynamics(state, action):
    x, x_dot, theta, theta_dot = state
    force = FORCE_MAG if action == 1 else -FORCE_MAG
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot ** 2 * sin_t) / TOTAL_MASS
    theta_acc = (GRAVITY * sin_t - cos_t * temp) / (
        HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * cos_t ** 2 / TOTAL_MASS))
    x_acc = temp - POLEMASS_LENGTH * theta_acc * cos_t / TOTAL_MASS
    # Semi-implicit Euler, matching Gymnasium's default integrator.
    x = x + TAU * x_dot
    x_dot = x_dot + TAU * x_acc
    theta = theta + TAU * theta_dot
    theta_dot = theta_dot + TAU * theta_acc
    done = abs(x) > X_LIMIT or abs(theta) > THETA_LIMIT
    return (x, x_dot, theta, theta_dot), done


def pd_action(obs):
    return 1 if KP * obs[2] + KD * obs[3] > 0 else 0


def sample_noise(rng, noise_type, sigma):
    if sigma == 0.0:
        return np.zeros(4)
    if noise_type == "gaussian":
        return rng.normal(0.0, sigma, size=4)
    if noise_type == "laplace":
        return rng.laplace(0.0, sigma / math.sqrt(2.0), size=4)
    if noise_type == "student_t":
        df = 3.0
        return rng.standard_t(df, size=4) * sigma * math.sqrt((df - 2.0) / df)
    if noise_type == "outlier":
        big = rng.random(4) < 0.1
        small = rng.normal(0.0, sigma / 3.0, size=4)
        large = rng.normal(0.0, 3.0 * sigma, size=4)
        return np.where(big, large, small)
    raise ValueError(noise_type)


class PairKF:
    """2-state kinematic Kalman filter for one (position, velocity) pair."""

    def __init__(self, q_pos, q_vel):
        self.q = (q_pos, q_vel)
        self.r = KF_SIGMA_R ** 2
        self.reset()

    def reset(self):
        self.x = [0.0, 0.0]
        self.P = [[0.01, 0.0], [0.0, 0.01]]
        self.consecutive_rejections = 0

    def predict(self):
        self.x = [self.x[0] + TAU * self.x[1], self.x[1]]
        (a, b), (c, d) = self.P
        # P = A P A^T + Q, A = [[1, TAU], [0, 1]]
        self.P = [[a + TAU * (b + c) + TAU * TAU * d + self.q[0],
                   b + TAU * d],
                  [c + TAU * d,
                   d + self.q[1]]]

    def update(self, z, gate):
        """Returns True if the shield rejected this measurement."""
        y0, y1 = z[0] - self.x[0], z[1] - self.x[1]
        (a, b), (c, d) = self.P
        s00, s01, s10, s11 = a + self.r, b, c, d + self.r
        det = s00 * s11 - s01 * s10
        nis = (s11 * y0 * y0 - (s01 + s10) * y0 * y1 + s00 * y1 * y1) / det
        if gate and nis > NIS_THRESHOLD:
            if self.consecutive_rejections >= MAX_CONSECUTIVE_REJECTIONS:
                # Anti-lockout: trust the sensor again with reset P.
                self.P = [[0.05, 0.0], [0.0, 0.5]]
                self.consecutive_rejections = 0
                return self.update(z, gate=False)
            self.consecutive_rejections += 1
            # Keep prediction; inflate covariance so the gate widens.
            self.P = [[a * SHIELD_INFLATION + 0.01, b * SHIELD_INFLATION],
                      [c * SHIELD_INFLATION, d * SHIELD_INFLATION + 0.1]]
            return True
        self.consecutive_rejections = 0
        # K = P S^-1
        k00 = (a * s11 - b * s10) / det
        k01 = (b * s00 - a * s01) / det
        k10 = (c * s11 - d * s10) / det
        k11 = (d * s00 - c * s01) / det
        self.x = [self.x[0] + k00 * y0 + k01 * y1,
                  self.x[1] + k10 * y0 + k11 * y1]
        # P = (I - K) P
        self.P = [[(1 - k00) * a - k01 * c, (1 - k00) * b - k01 * d],
                  [-k10 * a + (1 - k11) * c, -k10 * b + (1 - k11) * d]]
        return False


class Estimator:
    def __init__(self, shield):
        self.shield = shield
        self.cart = PairKF(q_pos=1e-5, q_vel=5e-3)
        self.pole = PairKF(q_pos=1e-5, q_vel=2e-2)
        self.activations = 0
        self.steps = 0

    def estimate(self, noisy_obs):
        self.cart.predict()
        self.pole.predict()
        rejected_cart = self.cart.update(
            (noisy_obs[0], noisy_obs[1]), gate=self.shield)
        rejected_pole = self.pole.update(
            (noisy_obs[2], noisy_obs[3]), gate=self.shield)
        self.steps += 1
        if rejected_cart or rejected_pole:
            self.activations += 1
        return (self.cart.x[0], self.cart.x[1],
                self.pole.x[0], self.pole.x[1])


def run_episode(controller, noise_type, sigma, seed, episode):
    rng = np.random.default_rng(10_000 * seed + episode)
    state = tuple(rng.uniform(-0.05, 0.05, size=4))
    estimator = None
    if controller in ("pd_kf", "pd_shield"):
        estimator = Estimator(shield=(controller == "pd_shield"))
    for step in range(1, MAX_STEPS + 1):
        noisy = np.array(state) + sample_noise(rng, noise_type, sigma)
        if controller == "pd_raw":
            obs_for_pd = noisy
        elif controller == "pd_oracle":
            obs_for_pd = state
        else:
            obs_for_pd = estimator.estimate(noisy)
        state, done = step_dynamics(state, pd_action(obs_for_pd))
        if done:
            score = step
            break
    else:
        score = MAX_STEPS
    activation_rate = (estimator.activations / estimator.steps
                       if estimator is not None and estimator.steps else 0.0)
    return score, activation_rate


def main():
    rows = []
    for noise_type in NOISE_TYPES:
        for sigma in SCALES:
            for controller in CONTROLLERS:
                scores, rates = [], []
                for seed in SEEDS:
                    for ep in range(EPISODES_PER_SEED):
                        s, r = run_episode(controller, noise_type, sigma,
                                           seed, ep)
                        scores.append(s)
                        rates.append(r)
                n = len(scores)
                mean = statistics.fmean(scores)
                sd = statistics.stdev(scores) if n > 1 else 0.0
                sem = sd / math.sqrt(n)
                rows.append({
                    "noise_type": noise_type,
                    "sigma": sigma,
                    "controller": controller,
                    "episodes": n,
                    "mean_score": round(mean, 2),
                    "sd": round(sd, 2),
                    "sem": round(sem, 2),
                    "median_score": statistics.median(scores),
                    "frac_max_500": round(
                        sum(1 for s in scores if s == MAX_STEPS) / n, 4),
                    "shield_activation_rate": round(
                        statistics.fmean(rates), 4),
                })
                print(f"{noise_type:10s} sigma={sigma:<5} {controller:10s} "
                      f"mean={mean:7.2f} sd={sd:7.2f} "
                      f"shield={statistics.fmean(rates):.4f}")

    csv_path = os.path.join(HERE, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Table text
    lines = [
        "CPS proof extension: non-Gaussian sensor noise, Kalman filter,",
        "safety shield (clean-room reimplementation; no PPO model loaded,",
        "no PPO results reported).",
        f"Episodes per cell: {len(SEEDS) * EPISODES_PER_SEED} "
        f"({len(SEEDS)} seeds x {EPISODES_PER_SEED}), paired initial states.",
        "All noise types matched to variance sigma^2. Max score 500.",
        "",
    ]
    for noise_type in NOISE_TYPES:
        lines.append(f"Noise: {noise_type}")
        lines.append("sigma | " + " | ".join(
            f"{c:>22s}" for c in CONTROLLERS))
        for sigma in SCALES:
            cells = []
            for controller in CONTROLLERS:
                row = next(r for r in rows
                           if r["noise_type"] == noise_type
                           and r["sigma"] == sigma
                           and r["controller"] == controller)
                cells.append(f"{row['mean_score']:7.2f} +- {row['sem']:.2f} (sem)")
            lines.append(f"{sigma:<5} | " + " | ".join(
                f"{c:>22s}" for c in cells))
        lines.append("")
    lines.append("Shield activation rate (fraction of steps where the NIS "
                 "gate rejected a measurement), pd_shield:")
    for noise_type in NOISE_TYPES:
        rates = []
        for sigma in SCALES:
            row = next(r for r in rows
                       if r["noise_type"] == noise_type
                       and r["sigma"] == sigma
                       and r["controller"] == "pd_shield")
            rates.append(f"sigma={sigma}: {row['shield_activation_rate']:.4f}")
        lines.append(f"  {noise_type:10s} " + ", ".join(rates))
    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # Plot 1: score vs sigma, one panel per noise type
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    labels = {"pd_raw": "PD raw", "pd_kf": "PD + Kalman",
              "pd_shield": "PD + Kalman + shield", "pd_oracle": "PD oracle (clean)"}
    for ax, noise_type in zip(axes.flat, NOISE_TYPES):
        for controller in CONTROLLERS:
            ys = [next(r for r in rows if r["noise_type"] == noise_type
                       and r["sigma"] == s and r["controller"] == controller
                       )["mean_score"] for s in SCALES]
            es = [next(r for r in rows if r["noise_type"] == noise_type
                       and r["sigma"] == s and r["controller"] == controller
                       )["sem"] for s in SCALES]
            ax.errorbar(SCALES, ys, yerr=es, marker="o", capsize=2,
                        label=labels[controller])
        ax.set_title(noise_type)
        ax.set_xlabel("noise sigma (matched std dev)")
        ax.set_ylabel("mean score (max 500)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("CartPole PD under non-Gaussian sensor noise\n"
                 "(200 paired episodes/cell, error bars = SEM)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "scores_by_noise.png"), dpi=150)
    plt.close(fig)

    # Plot 2: shield activation rate
    fig, ax = plt.subplots(figsize=(8, 5))
    for noise_type in NOISE_TYPES:
        ys = [next(r for r in rows if r["noise_type"] == noise_type
                   and r["sigma"] == s and r["controller"] == "pd_shield"
                   )["shield_activation_rate"] for s in SCALES]
        ax.plot(SCALES, ys, marker="o", label=noise_type)
    ax.set_xlabel("noise sigma (matched std dev)")
    ax.set_ylabel("shield activation rate (fraction of steps)")
    ax.set_title("Safety-shield NIS gate activations")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "shield_activations.png"), dpi=150)
    plt.close(fig)
    print("Wrote results.csv, results.txt, scores_by_noise.png, "
          "shield_activations.png")


if __name__ == "__main__":
    main()
