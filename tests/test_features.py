from __future__ import annotations

import numpy as np

from environment import make_placement_env
from features import board_features, candidate_features
from heuristic_agent import HeuristicAgent


def test_board_features_on_a_known_board():
    filled = np.zeros((1, 4, 4), dtype=bool)
    filled[0, 3, :] = [True, True, False, True]  # bottom row with a gap
    filled[0, 2, 0] = True
    filled[0, 1, 2] = True  # floating block: two holes beneath it

    lines, holes, bumpiness, aggregate_height = board_features(filled, cells_before=1)[0]

    assert lines == 0
    assert holes == 2
    assert aggregate_height == 2 + 1 + 3 + 1
    assert bumpiness == 1 + 2 + 2


def test_board_features_counts_cleared_lines():
    filled = np.zeros((1, 4, 4), dtype=bool)
    # 4 cells before + 4 placed - 0 left = two full rows of width 4 removed.
    assert board_features(filled, cells_before=4)[0, 0] == 2


def test_predicted_lines_match_the_environment():
    env = make_placement_env()
    agent = HeuristicAgent()
    observation, info = env.reset(seed=7)
    cleared_any = False
    for _ in range(300):
        features, usable = candidate_features(env, observation, info["action_mask"])
        action = agent.act(env, observation, info)
        assert usable[action]
        assert info["action_mask"][action]
        observation, _, terminated, truncated, info = env.step(action)
        assert features[action, 0] == info["lines_cleared"]
        cleared_any |= info["lines_cleared"] > 0
        if terminated or truncated:
            break
    env.close()
    assert cleared_any
