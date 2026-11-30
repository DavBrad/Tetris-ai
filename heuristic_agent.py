"""Hand-tuned feature agent: no training, just a weighted sum of board features.

This is the yardstick for the feature-based approach. Each candidate placement
is scored as a weighted sum of its features and the best one is played.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from features import candidate_features

# Order matches features.FEATURE_NAMES:
# lines cleared, holes, bumpiness, aggregate height.
DEFAULT_WEIGHTS = np.array([0.76, -0.36, -0.18, -0.51], dtype=np.float32)


class HeuristicAgent:
    """Plays the placement with the highest weighted feature score."""

    def __init__(self, weights: np.ndarray = DEFAULT_WEIGHTS):
        self.weights = np.asarray(weights, dtype=np.float32)

    def act(self, env: gym.Env, observation: np.ndarray, info: dict) -> int:
        features, usable = candidate_features(env, observation, info["action_mask"])
        return best_action(features @ self.weights, usable, info["action_mask"])


def best_action(scores: np.ndarray, usable: np.ndarray, action_mask: np.ndarray) -> int:
    """Pick the best usable action, or any legal one if every move loses."""
    if usable.any():
        return int(np.where(usable, scores, -np.inf).argmax())
    return int(np.flatnonzero(action_mask)[0])
