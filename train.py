"""Train semi-gradient SARSA with tile coding on Mountain Car.

Run with:  python train.py

Pipeline:
1. Train SemiGradientSarsa for N_EPISODES episodes (step cap per episode).
2. Save the learning curve (steps per episode, log-scale y) to
   learning_curve.png.
3. Run gradient Monte Carlo policy evaluation for MC_EPISODES episodes under
   the learned greedy policy and save a cost-to-go surface plot to
   cost_to_go.png (left panel: -max_a q from SARSA; right panel: the MC
   state-value estimate as a cost, -v).
4. Run a few greedy evaluation episodes and print the mean steps to goal.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend; must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np

from agents import GradientMonteCarloPolicyEval, SemiGradientSarsa
from env import N_ACTIONS, POS_MAX, POS_MIN, VEL_MAX, VEL_MIN, MountainCar
from tiles import TileCoder

# ---- hyperparameters -------------------------------------------------------
SEED = 0
N_EPISODES = 300
MAX_STEPS = 1000          # per-episode step cap
N_TILINGS = 8
N_BINS = 8
ALPHA = 0.1               # SARSA step size, divided by N_TILINGS internally
GAMMA = 1.0
EPSILON = 0.05
MC_EPISODES = 50
MC_ALPHA = 0.05
N_GREEDY_EVAL = 5
PROGRESS_EVERY = 25


def run_episode(env: MountainCar, agent: SemiGradientSarsa, learn: bool = True) -> int:
    """Play one episode with SARSA; return the number of steps taken."""
    state = env.reset()
    features = agent.coder.active_features(state)
    action = agent.select_action(features) if learn else int(np.argmax(agent.q_all(features)))

    for step in range(1, MAX_STEPS + 1):
        next_state, reward, done = env.step(action)
        if done:
            if learn:
                agent.update(features, action, reward, None, None)
            return step
        next_features = agent.coder.active_features(next_state)
        if learn:
            next_action = agent.select_action(next_features)
            agent.update(features, action, reward, next_features, next_action)
        else:
            next_action = int(np.argmax(agent.q_all(next_features)))
        features, action = next_features, next_action
    return MAX_STEPS


def train(env: MountainCar, agent: SemiGradientSarsa) -> list[int]:
    steps_history: list[int] = []
    for episode in range(1, N_EPISODES + 1):
        steps = run_episode(env, agent, learn=True)
        agent.end_episode()
        steps_history.append(steps)
        if episode % PROGRESS_EVERY == 0 or episode == 1:
            window = steps_history[-PROGRESS_EVERY:]
            running_avg = sum(window) / len(window)
            print(
                f"episode {episode:4d} | steps {steps:4d} | "
                f"running avg (last {len(window):2d}) {running_avg:7.1f}"
            )
    return steps_history


def plot_learning_curve(steps_history: list[int], path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(steps_history) + 1), steps_history, lw=0.8, alpha=0.6, label="per episode")
    # Smoothed view for readability.
    window = 20
    if len(steps_history) >= window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(np.asarray(steps_history, dtype=float), kernel, mode="valid")
        ax.plot(
            range(window, len(steps_history) + 1),
            smoothed,
            lw=2.0,
            label=f"{window}-episode moving avg",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps to goal (log scale)")
    ax.set_title("Semi-gradient SARSA with tile coding on Mountain Car")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def mc_policy_evaluation(
    env: MountainCar, agent: SemiGradientSarsa, coder: TileCoder
) -> GradientMonteCarloPolicyEval:
    """Gradient MC prediction of v under the learned greedy policy."""
    evaluator = GradientMonteCarloPolicyEval(coder, alpha=MC_ALPHA, gamma=GAMMA)
    for _ in range(MC_EPISODES):
        state = env.reset()
        states: list[tuple[float, float]] = []
        rewards: list[float] = []
        for _ in range(MAX_STEPS):
            action = agent.greedy_action(state)
            next_state, reward, done = env.step(action)
            states.append(state)
            rewards.append(reward)
            state = next_state
            if done:
                break
        evaluator.update_from_episode(states, rewards)
    return evaluator


def plot_cost_to_go(
    agent: SemiGradientSarsa,
    evaluator: GradientMonteCarloPolicyEval,
    path: str,
    resolution: int = 40,
) -> None:
    positions = np.linspace(POS_MIN, POS_MAX, resolution)
    velocities = np.linspace(VEL_MIN, VEL_MAX, resolution)
    pos_grid, vel_grid = np.meshgrid(positions, velocities)

    sarsa_cost = np.zeros_like(pos_grid)
    mc_cost = np.zeros_like(pos_grid)
    for i in range(resolution):
        for j in range(resolution):
            state = (float(pos_grid[i, j]), float(vel_grid[i, j]))
            features = agent.coder.active_features(state)
            sarsa_cost[i, j] = -float(np.max(agent.q_all(features)))
            mc_cost[i, j] = -evaluator.value(state)

    fig = plt.figure(figsize=(13, 5.5))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(pos_grid, vel_grid, sarsa_cost, cmap="viridis", linewidth=0)
    ax1.set_xlabel("Position")
    ax1.set_ylabel("Velocity")
    ax1.set_zlabel("Cost-to-go")
    ax1.set_title("SARSA: -max_a q(s, a)")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(pos_grid, vel_grid, mc_cost, cmap="plasma", linewidth=0)
    ax2.set_xlabel("Position")
    ax2.set_ylabel("Velocity")
    ax2.set_zlabel("Cost-to-go")
    ax2.set_title("Gradient MC evaluation: -v(s)")

    fig.suptitle("Mountain Car cost-to-go surfaces")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def greedy_evaluation(env: MountainCar, agent: SemiGradientSarsa) -> None:
    steps_list = [run_episode(env, agent, learn=False) for _ in range(N_GREEDY_EVAL)]
    mean_steps = sum(steps_list) / len(steps_list)
    print(f"greedy evaluation over {N_GREEDY_EVAL} episodes: "
          f"steps {steps_list}, mean {mean_steps:.1f}")


def main() -> None:
    env = MountainCar(seed=SEED)
    coder = TileCoder(
        low=(POS_MIN, VEL_MIN),
        high=(POS_MAX, VEL_MAX),
        n_tilings=N_TILINGS,
        n_bins=N_BINS,
    )
    agent = SemiGradientSarsa(
        coder,
        n_actions=N_ACTIONS,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON,
        seed=SEED,
    )

    print(f"training semi-gradient SARSA: {N_EPISODES} episodes, "
          f"{N_TILINGS} tilings x {N_BINS}x{N_BINS} bins "
          f"({coder.n_features} features)")
    steps_history = train(env, agent)
    plot_learning_curve(steps_history, "learning_curve.png")

    print(f"running gradient MC policy evaluation for {MC_EPISODES} episodes "
          f"under the learned greedy policy")
    evaluator = mc_policy_evaluation(env, agent, coder)
    plot_cost_to_go(agent, evaluator, "cost_to_go.png")

    greedy_evaluation(env, agent)


if __name__ == "__main__":
    main()
