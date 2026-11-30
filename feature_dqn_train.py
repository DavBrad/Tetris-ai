"""Train a small value network on board features (a feature-based DQN).

Instead of learning Q(raw boards, action), the network learns V(board after
placement) from four features of that board. To act, it scores every candidate
placement and plays the best legal one, so illegal moves are never chosen.

    python feature_dqn_train.py --steps 60000 --output models/feature_dqn.pt
"""

from __future__ import annotations

import argparse
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from environment import make_placement_env
from features import N_FEATURES, candidate_features
from heuristic_agent import best_action

# Rough upper ranges of each feature, used to keep network inputs near [0, 1].
# Order matches features.FEATURE_NAMES.
FEATURE_SCALE = np.array([4.0, 40.0, 60.0, 200.0], dtype=np.float32)

GAMMA = 0.99
GAME_OVER_REWARD = -1.0
TRAIN_SEED_OFFSET = 1_000_000  # keeps training games apart from evaluation seeds


def make_network(hidden: int = 64) -> nn.Module:
    return nn.Sequential(
        nn.Linear(N_FEATURES, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
    )


def placement_reward(lines_cleared: int) -> float:
    """Small reward for surviving a piece, larger for clearing several rows."""
    return 0.1 + float(lines_cleared) ** 2


class FeatureDQNAgent:
    """Greedy player backed by a trained value network."""

    def __init__(self, network: nn.Module):
        self.network = network.eval()

    @classmethod
    def load(cls, path: str | Path) -> "FeatureDQNAgent":
        checkpoint = torch.load(path, map_location="cpu")
        network = make_network(checkpoint["hidden"])
        network.load_state_dict(checkpoint["state_dict"])
        return cls(network)

    def act(self, env, observation, info) -> int:
        features, usable = candidate_features(env, observation, info["action_mask"])
        return best_action(values(self.network, features), usable, info["action_mask"])


def values(network: nn.Module, features: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        scaled = torch.from_numpy(features / FEATURE_SCALE)
        return network(scaled).squeeze(-1).numpy()


def save(network: nn.Module, hidden: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden": hidden, "state_dict": network.state_dict()}, path)


def greedy_pieces(network: nn.Module, seeds: range, max_pieces: int) -> float:
    """Average pieces placed by the greedy policy on fixed validation games."""
    env = make_placement_env()
    agent = FeatureDQNAgent(network)
    totals = []
    for seed in seeds:
        observation, info = env.reset(seed=seed)
        pieces, done = 0, False
        while not done and pieces < max_pieces:
            observation, _, terminated, truncated, info = env.step(
                agent.act(env, observation, info)
            )
            pieces += 1
            done = terminated or truncated
        totals.append(pieces)
    env.close()
    network.train()
    return float(np.mean(totals))


def train(
    steps: int,
    output: Path,
    seed: int = 42,
    hidden: int = 64,
    batch_size: int = 256,
    buffer_size: int = 50_000,
    learning_rate: float = 1e-3,
    learning_starts: int = 1_000,
    target_update_interval: int = 500,
    exploration_fraction: float = 0.5,
    exploration_final_eps: float = 0.01,
    max_episode_pieces: int = 1_000,
    eval_interval: int = 5_000,
    eval_games: int = 10,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = make_placement_env()
    n_actions = env.action_space.n
    network = make_network(hidden)
    target_network = make_network(hidden)
    target_network.load_state_dict(network.state_dict())
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    loss_fn = nn.SmoothL1Loss()

    # Each entry: features of the board we moved to, reward, the candidate
    # boards on offer afterwards, which of those are usable, and whether the
    # game ended.
    buffer: deque = deque(maxlen=buffer_size)
    validation_seeds = range(TRAIN_SEED_OFFSET - eval_games, TRAIN_SEED_OFFSET)
    best_validation = -1.0

    episode = 0
    observation, info = env.reset(seed=TRAIN_SEED_OFFSET + episode)
    features, usable = candidate_features(env, observation, info["action_mask"])
    episode_pieces = 0
    recent_pieces: deque = deque(maxlen=20)

    for step in range(1, steps + 1):
        progress = min(1.0, step / (exploration_fraction * steps))
        epsilon = 1.0 + progress * (exploration_final_eps - 1.0)

        if usable.any() and rng.random() < epsilon:
            action = int(rng.choice(np.flatnonzero(usable)))
        else:
            action = best_action(values(network, features), usable, info["action_mask"])

        chosen = features[action].copy()
        observation, _, terminated, truncated, info = env.step(action)
        episode_pieces += 1
        reward = GAME_OVER_REWARD if terminated else placement_reward(info["lines_cleared"])

        if terminated:
            next_features = np.zeros((n_actions, N_FEATURES), dtype=np.float32)
            next_usable = np.zeros(n_actions, dtype=bool)
        else:
            next_features, next_usable = candidate_features(
                env, observation, info["action_mask"]
            )
        buffer.append((chosen, reward, next_features, next_usable, terminated))
        features, usable = next_features, next_usable

        if terminated or truncated or episode_pieces >= max_episode_pieces:
            recent_pieces.append(episode_pieces)
            episode += 1
            observation, info = env.reset(seed=TRAIN_SEED_OFFSET + episode)
            features, usable = candidate_features(env, observation, info["action_mask"])
            episode_pieces = 0

        if step >= learning_starts:
            batch = random.sample(buffer, batch_size)
            b_chosen, b_reward, b_next, b_usable, b_done = map(np.array, zip(*batch))
            scale = torch.from_numpy(FEATURE_SCALE)
            with torch.no_grad():
                next_values = target_network(torch.from_numpy(b_next) / scale).squeeze(-1)
                next_values = next_values.masked_fill(~torch.from_numpy(b_usable), -torch.inf)
                best_next = next_values.max(dim=1).values
                # No usable placement left means the game is about to end.
                best_next = torch.where(torch.isinf(best_next), 0.0, best_next)
                best_next = best_next * (1.0 - torch.from_numpy(b_done.astype(np.float32)))
                target = torch.from_numpy(b_reward.astype(np.float32)) + GAMMA * best_next

            prediction = network(torch.from_numpy(b_chosen) / scale).squeeze(-1)
            loss = loss_fn(prediction, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 10.0)
            optimizer.step()

            if step % target_update_interval == 0:
                target_network.load_state_dict(network.state_dict())

        if step % eval_interval == 0 or step == steps:
            validation = greedy_pieces(network, validation_seeds, max_episode_pieces)
            mean_recent = np.mean(recent_pieces) if recent_pieces else 0.0
            note = ""
            if validation >= best_validation:
                best_validation = validation
                save(network, hidden, output)
                note = "  (saved)"
            print(
                f"step {step:>7}  eps {epsilon:.2f}  episodes {episode:>5}  "
                f"train pieces {mean_recent:7.1f}  "
                f"validation pieces {validation:7.1f}{note}",
                flush=True,
            )

    env.close()
    print(f"Best validation pieces: {best_validation:.1f}. Model saved to {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("models/feature_dqn.pt"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.steps, args.output, seed=args.seed, hidden=args.hidden)
