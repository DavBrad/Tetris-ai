"""Hand-crafted board features for placement-level Tetris agents.

The placement environment returns one candidate board per action: the board as
it would look after dropping the current piece there (with any full rows
already removed). Instead of feeding those raw boards to a network, the agents
in this module's callers describe each candidate with four numbers:

    lines cleared, holes, bumpiness, aggregate height
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

FEATURE_NAMES = ("lines_cleared", "holes", "bumpiness", "aggregate_height")
N_FEATURES = len(FEATURE_NAMES)
CELLS_PER_PIECE = 4


def playfield(boards: np.ndarray, height: int, width: int, padding: int) -> np.ndarray:
    """Cut the collision padding off one board or a stack of boards."""
    return boards[..., :height, padding : padding + width]


def board_features(filled: np.ndarray, cells_before: int) -> np.ndarray:
    """Compute the features for a stack of boards.

    Args:
        filled: Boolean array of shape (n, height, width), True where occupied.
        cells_before: Occupied cells on the board before the piece was placed.

    Returns:
        Float array of shape (n, 4), ordered as FEATURE_NAMES.
    """
    n, height, width = filled.shape
    has_block = filled.any(axis=1)
    column_heights = np.where(has_block, height - filled.argmax(axis=1), 0)

    cells_after = filled.sum(axis=(1, 2))
    aggregate_height = column_heights.sum(axis=1)
    holes = aggregate_height - cells_after
    bumpiness = np.abs(np.diff(column_heights, axis=1)).sum(axis=1)
    lines_cleared = (cells_before + CELLS_PER_PIECE - cells_after) / width

    return np.stack(
        [lines_cleared, holes, bumpiness, aggregate_height], axis=1
    ).astype(np.float32)


def candidate_features(
    env: gym.Env, observation: np.ndarray, action_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Describe every candidate placement in a placement-env observation.

    Returns:
        features: Float array (n_actions, 4). Rows of unusable actions are zero.
        usable: Boolean array (n_actions,), True for placements that are legal
            and do not immediately end the game.
    """
    base = env.unwrapped
    height, width, padding = base.height, base.width, base.padding

    candidates = np.asarray(observation)
    legal = np.asarray(action_mask, dtype=bool)
    # The wrapper marks a placement that ends the game with an all-zero board.
    # A real board always keeps its non-zero collision padding.
    game_over = candidates.reshape(len(candidates), -1).max(axis=1) == 0
    usable = legal & ~game_over

    cells_before = int((playfield(base.board, height, width, padding) != 0).sum())
    filled = playfield(candidates, height, width, padding) != 0
    features = board_features(filled, cells_before)
    features[~usable] = 0.0
    return features, usable
