"""Tile coding: sparse binary features for continuous 2D states.

Why overlapping, offset tilings?
A single grid gives coarse generalization: every state in a tile shares one
weight, so nearby states get identical values and the resolution is limited
to the tile width. Stacking several identical grids, each shifted by a
fraction of a tile width, fixes both problems at once. Any state activates
exactly one tile per tiling, so its value is a sum of n_tilings weights.
Two states that are close together share most of their active tiles (broad
generalization), while states a small distance apart already differ in at
least one tiling, giving an effective resolution of tile_width / n_tilings
without exploding the number of features. Because exactly n_tilings
features are active for any state, learning rates can be normalized by
n_tilings and updates stay well conditioned.
"""

from __future__ import annotations

import math

import numpy as np


class TileCoder:
    """Maps a continuous 2D state to one active feature index per tiling.

    Total feature count is n_tilings * n_bins * n_bins. Each tiling i is
    shifted by asymmetric offsets -- (1*i, 3*i) units of the base offset
    (tile_width / n_tilings), taken modulo one tile width -- so the tilings
    do not line up along the diagonal, which spreads generalization more
    evenly than symmetric uniform offsets.
    """

    def __init__(
        self,
        low: tuple[float, float],
        high: tuple[float, float],
        n_tilings: int = 8,
        n_bins: int = 8,
    ) -> None:
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.n_tilings = n_tilings
        self.n_bins = n_bins
        self.n_features = n_tilings * n_bins * n_bins

        # Width of one tile in each state dimension.
        self.tile_width = (self.high - self.low) / n_bins

        # Asymmetric displacement pattern (1, 3) per dimension, wrapped so the
        # shift always stays within one tile width.
        base = self.tile_width / n_tilings
        self.offsets = np.empty((n_tilings, 2), dtype=np.float64)
        for i in range(n_tilings):
            self.offsets[i, 0] = (1 * i % n_tilings) * base[0]
            self.offsets[i, 1] = (3 * i % n_tilings) * base[1]

    def active_features(self, state: tuple[float, float]) -> np.ndarray:
        """Return n_tilings flat feature indices, one per tiling."""
        s = np.asarray(state, dtype=np.float64)
        indices = np.empty(self.n_tilings, dtype=np.int64)
        for i in range(self.n_tilings):
            # Shift the state by this tiling's offset, then bucket it.
            shifted = s - self.low + self.offsets[i]
            col = int(math.floor(shifted[0] / self.tile_width[0]))
            row = int(math.floor(shifted[1] / self.tile_width[1]))
            # Clip so boundary states (and the offset overhang) stay in range.
            col = min(max(col, 0), self.n_bins - 1)
            row = min(max(row, 0), self.n_bins - 1)
            indices[i] = i * self.n_bins * self.n_bins + row * self.n_bins + col
        return indices
