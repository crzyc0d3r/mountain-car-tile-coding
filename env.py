"""Classic Mountain Car environment with continuous state, implemented inline.

State:   (position, velocity)
         position in [-1.2, 0.6], velocity in [-0.07, 0.07]
Actions: 0 = reverse throttle, 1 = coast, 2 = forward throttle
Reward:  -1 on every step (the agent is pushed to finish fast)
Goal:    episode terminates when position >= 0.5

The car's engine is too weak to drive straight up the hill, so the only
winning strategy is to rock back and forth to build momentum. This makes
the problem a nice testbed for value-function approximation: the optimal
value function has a spiral structure over (position, velocity) that a
lookup table over a continuous space cannot represent.
"""

from __future__ import annotations

import math

import numpy as np

# State-space bounds (used by the tile coder as well).
POS_MIN, POS_MAX = -1.2, 0.6
VEL_MIN, VEL_MAX = -0.07, 0.07
GOAL_POS = 0.5

N_ACTIONS = 3


class MountainCar:
    """Deterministic Mountain Car dynamics with a seedable reset distribution."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.pos = 0.0
        self.vel = 0.0

    def reset(self) -> tuple[float, float]:
        """Start at a random position on the valley floor with zero velocity."""
        self.pos = float(self.rng.uniform(-0.6, -0.4))
        self.vel = 0.0
        return (self.pos, self.vel)

    def step(self, action: int) -> tuple[tuple[float, float], float, bool]:
        """Apply one action. Returns (next_state, reward, done)."""
        if action not in (0, 1, 2):
            raise ValueError(f"action must be 0, 1, or 2, got {action!r}")

        # Classic dynamics: throttle term plus gravity along the curved track.
        self.vel += 0.001 * (action - 1) - 0.0025 * math.cos(3.0 * self.pos)
        self.vel = min(max(self.vel, VEL_MIN), VEL_MAX)

        self.pos += self.vel
        self.pos = min(max(self.pos, POS_MIN), POS_MAX)

        # Hitting the left wall kills all momentum.
        if self.pos <= POS_MIN:
            self.vel = 0.0

        done = self.pos >= GOAL_POS
        reward = -1.0
        return (self.pos, self.vel), reward, done
