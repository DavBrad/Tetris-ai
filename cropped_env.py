"""Placement environment that shows each candidate as the bare 20x10 playfield.

The stock tetris-gymnasium wrapper returns every candidate board with its
collision padding (24x18). The candidate-scoring models (MX series) were
trained on boards with that padding cut off, which was originally done by
editing the installed library file. This wrapper does the same crop from
inside the repository, so those models run on an unmodified install.

Nothing else changes: illegal placements are still all-ones boards and
placements that end the game are still all-zero boards.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from environment import make_placement_env


class CropPlayfield(gym.ObservationWrapper):
    """Cut the collision padding off every candidate board."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        base = env.unwrapped
        self._rows = slice(0, base.height)
        self._columns = slice(base.padding, base.padding + base.width)
        self.observation_space = Box(
            low=0,
            high=base.height * base.width,
            shape=(env.observation_space.shape[0], base.height, base.width),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(observation[:, self._rows, self._columns])


def make_cropped_placement_env(
    render_mode: str | None = None,
    render_upscale: int = 24,
) -> gym.Env:
    """Placement environment with (40, 20, 10) observations."""
    return CropPlayfield(make_placement_env(render_mode, render_upscale))
