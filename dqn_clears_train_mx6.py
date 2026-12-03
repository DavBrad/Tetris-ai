"""MX-6: the candidate-scoring DQN with two hidden layers of 512.

Same training settings as dqn_clears_train2.py. The only differences are the
network size and that the 20x10 crop comes from cropped_env.py instead of an
edited copy of the library, so this runs on a stock tetris-gymnasium install.

    python dqn_clears_train_mx6.py
"""

from __future__ import annotations

import argparse

import numpy as np
import torch.nn as nn
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback

from candidate_policy import CandidateDQNPolicy, CandidateQNetwork
from clears_reward import ClearRewardWrapper
from cropped_env import make_cropped_placement_env

SEED = 42
MODEL_NAME = "tetris_dqnclears_mX-6_5000"


class MX6QNetwork(CandidateQNetwork):
    """MX6: 200 -> 512 -> 512 -> 1, applied to each of the 40 candidates."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_net = nn.Sequential(
            nn.Linear(200, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )


class MX6DQNPolicy(CandidateDQNPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return MX6QNetwork(**net_args)


def create_env():
    return ClearRewardWrapper(make_cropped_placement_env(render_mode="rgb_array"))


def main(model_name: str, total_timesteps: int, progress_bar: bool) -> None:
    np.random.seed(SEED)
    env = create_env()
    model = DQN(
        MX6DQNPolicy,
        env,
        learning_rate=1e-4,
        buffer_size=500_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=1,
        tau=1,
        train_freq=4,
        target_update_interval=10_000,
        gradient_steps=1,
        exploration_fraction=0.15,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        verbose=1,
        tensorboard_log="./tensorboard",
        device="auto",
        seed=SEED,
        # 500,000 moves of 40 boards each is about 30 GB when every board is
        # stored twice (before and after the move). Storing each once halves
        # that without changing what the model learns from.
        optimize_memory_usage=True,
        replay_buffer_kwargs=dict(handle_timeout_termination=False),
    )
    # The final model is only written at the end, so keep intermediate copies.
    checkpoints = CheckpointCallback(
        save_freq=500_000, save_path="checkpoints", name_prefix=model_name
    )
    model.learn(
        total_timesteps=total_timesteps, progress_bar=progress_bar, callback=checkpoints
    )
    model.save(model_name)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--name", default=MODEL_NAME)
    parser.add_argument("--no-progress-bar", action="store_true")
    args = parser.parse_args()
    main(args.name, args.timesteps, not args.no_progress_bar)
