from __future__ import annotations

import numpy as np

from board_dqn_train import BoardDQNAgent, candidate_boards, train
from environment import make_placement_env
from feature_dqn_train import placement_reward
from heuristic_agent import HeuristicAgent


def test_candidate_boards_are_cropped_binary_and_masked():
    env = make_placement_env()
    observation, info = env.reset(seed=7)
    cells, rewards, usable = candidate_boards(env, observation, info["action_mask"])
    env.close()

    assert cells.shape == (40, 200)
    assert set(np.unique(cells)) <= {0, 1}
    assert usable.any() and not usable.all()  # some rotations never fit
    assert not usable[~np.asarray(info["action_mask"], dtype=bool)].any()
    assert (cells[~usable] == 0).all()
    assert (rewards[~usable] == 0).all()
    # First piece on an empty board: four cells, no rows cleared.
    assert (cells[usable].sum(axis=1) == 4).all()
    assert np.allclose(rewards[usable], placement_reward(0))


def test_predicted_rewards_match_the_environment():
    # Played by the heuristic so that rows actually get cleared.
    env = make_placement_env()
    player = HeuristicAgent()
    observation, info = env.reset(seed=7)
    cleared_any = False
    for _ in range(300):
        _, rewards, usable = candidate_boards(env, observation, info["action_mask"])
        action = player.act(env, observation, info)
        assert usable[action]
        observation, _, terminated, truncated, info = env.step(action)
        assert np.isclose(rewards[action], placement_reward(info["lines_cleared"]))
        cleared_any |= info["lines_cleared"] > 0
        if terminated or truncated:
            break
    env.close()
    assert cleared_any


def test_short_training_run_saves_a_playable_model(tmp_path):
    model = tmp_path / "board_dqn.pt"
    log = tmp_path / "curve.csv"
    train(
        steps=300,
        output=model,
        log=log,
        hidden=16,
        batch_size=32,
        buffer_size=500,
        learning_starts=50,
        eval_interval=150,
        eval_games=1,
        max_episode_pieces=30,
    )

    assert len(log.read_text(encoding="utf-8").splitlines()) == 3  # header + 2 rows

    agent = BoardDQNAgent.load(model)
    env = make_placement_env()
    observation, info = env.reset(seed=3)
    action = agent.act(env, observation, info)
    env.close()
    assert info["action_mask"][action]
