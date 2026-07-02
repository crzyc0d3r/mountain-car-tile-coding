"""Linear value-function learners over binary tile-coded features.

Both learners exploit the same trick: with binary features, the linear value
q(s, a) = w_a . x(s) reduces to summing the weights at the active feature
indices, and the gradient of q with respect to w_a is just the (sparse)
feature vector itself. Updates therefore touch only n_tilings weights.

Two update rules are implemented:

* SemiGradientSarsa (control): the TD target r + gamma * q(s', a') itself
  depends on the weights, but the gradient is taken only through the
  estimate q(s, a) and NOT through the target -- that half-taken gradient is
  what makes the method "semi-gradient".

* GradientMonteCarloPolicyEval (prediction only): the target is the full
  observed return G_t, which does not depend on the weights, so the update
  is a true stochastic gradient step on the mean squared value error.
"""

from __future__ import annotations

import numpy as np

from tiles import TileCoder


class SemiGradientSarsa:
    """Epsilon-greedy SARSA control with linear function approximation.

    weights has shape (n_actions, n_features); q(s, a) is the sum of
    weights[a, f] over the active tile indices f.
    """

    def __init__(
        self,
        coder: TileCoder,
        n_actions: int = 3,
        alpha: float = 0.1,          # per-tiling step size; divided by n_tilings
        gamma: float = 1.0,
        epsilon: float = 0.05,
        epsilon_decay: float = 1.0,  # multiply epsilon by this each episode (1.0 = off)
        epsilon_min: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.coder = coder
        self.n_actions = n_actions
        self.alpha = alpha / coder.n_tilings
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros((n_actions, coder.n_features), dtype=np.float64)

    # ---- value queries ----------------------------------------------------

    def q(self, features: np.ndarray, action: int) -> float:
        """Action value: sum of this action's weights over active features."""
        return float(self.weights[action, features].sum())

    def q_all(self, features: np.ndarray) -> np.ndarray:
        """Action values for every action at once, shape (n_actions,)."""
        return self.weights[:, features].sum(axis=1)

    # ---- policies ---------------------------------------------------------

    def greedy_action(self, state: tuple[float, float]) -> int:
        features = self.coder.active_features(state)
        return int(np.argmax(self.q_all(features)))

    def select_action(self, features: np.ndarray) -> int:
        """Epsilon-greedy over the current action values."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_all(features)))

    # ---- learning ---------------------------------------------------------

    def update(
        self,
        features: np.ndarray,
        action: int,
        reward: float,
        next_features: np.ndarray | None,
        next_action: int | None,
    ) -> None:
        """One semi-gradient SARSA step.

        target = r + gamma * q(s', a'), with the bootstrap term dropped at
        terminal states (pass next_features=None). The TD error scales the
        gradient of q(s, a) only -- with binary tiles, that means adding
        alpha * delta to each active weight of the taken action.
        """
        estimate = self.q(features, action)
        if next_features is None:
            target = reward
        else:
            target = reward + self.gamma * self.q(next_features, next_action)
        delta = target - estimate
        self.weights[action, features] += self.alpha * delta

    def end_episode(self) -> None:
        """Optional epsilon decay hook, called once per episode."""
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)


class GradientMonteCarloPolicyEval:
    """Gradient Monte Carlo PREDICTION of the state-value function v(s).

    This is policy evaluation, not control: the policy is fixed (supplied by
    the caller, e.g. the greedy policy of a trained SARSA agent) and we only
    estimate how good its states are. After each complete episode, every
    visited state's value estimate is nudged toward the full observed return
    G_t. Because G_t is a sample of the true target and does not depend on
    the weights, this is a genuine stochastic-gradient step -- no "semi".
    """

    def __init__(
        self,
        coder: TileCoder,
        alpha: float = 0.05,  # per-tiling step size; divided by n_tilings
        gamma: float = 1.0,
    ) -> None:
        self.coder = coder
        self.alpha = alpha / coder.n_tilings
        self.gamma = gamma
        self.weights = np.zeros(coder.n_features, dtype=np.float64)

    def value(self, state: tuple[float, float]) -> float:
        features = self.coder.active_features(state)
        return float(self.weights[features].sum())

    def update_from_episode(
        self, states: list[tuple[float, float]], rewards: list[float]
    ) -> None:
        """Monte Carlo update after a finished episode.

        states[t] is the state at time t and rewards[t] the reward received
        after acting in it. Returns are computed backward, then each state's
        estimate is moved toward its return (true gradient of the squared
        error under linear approximation with binary features).
        """
        if len(states) != len(rewards):
            raise ValueError("states and rewards must have equal length")
        g = 0.0
        returns = [0.0] * len(rewards)
        for t in range(len(rewards) - 1, -1, -1):
            g = rewards[t] + self.gamma * g
            returns[t] = g
        for state, g_t in zip(states, returns):
            features = self.coder.active_features(state)
            estimate = self.weights[features].sum()
            self.weights[features] += self.alpha * (g_t - estimate)
