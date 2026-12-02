"""Train a value network on raw board cells, with no hand-crafted features.

This is the raw-board counterpart of feature_dqn_train.py. The network sees
only the 200 cells (20 x 10, filled or empty) of a candidate board and returns
one number: how good it is to be left with that board. To act, every candidate
placement is scored as

    reward for the placement + GAMMA * network(board after the placement)

and the best usable one is played. Illegal placements and placements that end
the game are never chosen, exactly as in the feature agents.

The reward, discount, exploration schedule and validation games are the same
as feature_dqn_train.py, so the two differ only in what the network is shown.

    python board_dqn_train.py --steps 200000 --output models/board_dqn.pt
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from environment import make_placement_env
from feature_dqn_train import (
    GAME_OVER_REWARD,
    GAMMA,
    TRAIN_SEED_OFFSET,
    placement_reward,
)
from features import CELLS_PER_PIECE, playfield

LOG_FIELDS = ("step", "epsilon", "episodes", "train_pieces", "validation_pieces", "saved")


def make_network(n_cells: int, hidden: int = 256) -> nn.Module:
    return nn.Sequential(
        nn.Linear(n_cells, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
    )


def candidate_boards(env, observation, action_mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Describe every candidate placement by its raw cells.

    Returns:
        cells: uint8 array (n_actions, height * width), 1 where occupied. Rows
            of unusable actions are zero.
        rewards: Float array (n_actions,), the reward each placement would earn.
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

    filled = playfield(candidates, height, width, padding) != 0
    cells = filled.reshape(len(candidates), height * width).astype(np.uint8)
    cells[~usable] = 0

    # Rows removed by a placement, from the cell count alone. This is the
    # environment's own outcome for the move, not a judgement about the board.
    cells_before = int((playfield(base.board, height, width, padding) != 0).sum())
    lines_cleared = (cells_before + CELLS_PER_PIECE - filled.sum(axis=(1, 2))) / width
    rewards = (0.1 + lines_cleared**2).astype(np.float32)
    rewards[~usable] = 0.0
    return cells, rewards, usable


def pick_action(scores: np.ndarray, usable: np.ndarray, action_mask: np.ndarray) -> int:
    """Best usable action, or any legal one if every move loses."""
    if usable.any():
        return int(np.where(usable, scores, -np.inf).argmax())
    return int(np.flatnonzero(action_mask)[0])


def placement_scores(network: nn.Module, cells: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        board_values = network(torch.from_numpy(cells).float()).squeeze(-1).numpy()
    return rewards + GAMMA * board_values


class BoardDQNAgent:
    """Greedy player backed by a value network trained on raw cells."""

    def __init__(self, network: nn.Module):
        self.network = network.eval()

    @classmethod
    def load(cls, path: str | Path) -> "BoardDQNAgent":
        checkpoint = torch.load(path, map_location="cpu")
        network = make_network(checkpoint["n_cells"], checkpoint["hidden"])
        network.load_state_dict(checkpoint["state_dict"])
        return cls(network)

    def act(self, env, observation, info) -> int:
        cells, rewards, usable = candidate_boards(env, observation, info["action_mask"])
        scores = placement_scores(self.network, cells, rewards)
        return pick_action(scores, usable, info["action_mask"])


def save(network: nn.Module, n_cells: int, hidden: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"n_cells": n_cells, "hidden": hidden, "state_dict": network.state_dict()}, path
    )


def greedy_pieces(network: nn.Module, seeds: range, max_pieces: int) -> float:
    """Average pieces placed by the greedy policy on fixed validation games."""
    env = make_placement_env()
    agent = BoardDQNAgent(network)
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


class ReplayBuffer:
    """Fixed-size ring buffer of (board we moved to, what was on offer next)."""

    def __init__(self, size: int, n_actions: int, n_cells: int):
        self.chosen = np.zeros((size, n_cells), dtype=np.uint8)
        self.next_cells = np.zeros((size, n_actions, n_cells), dtype=np.uint8)
        self.next_rewards = np.zeros((size, n_actions), dtype=np.float32)
        self.next_usable = np.zeros((size, n_actions), dtype=bool)
        self.size = size
        self.count = 0
        self.position = 0

    def add(self, chosen, next_cells, next_rewards, next_usable) -> None:
        i = self.position
        self.chosen[i] = chosen
        self.next_cells[i] = next_cells
        self.next_rewards[i] = next_rewards
        self.next_usable[i] = next_usable
        self.position = (i + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, rng: np.random.Generator, batch_size: int):
        index = rng.integers(0, self.count, size=batch_size)
        return (
            torch.from_numpy(self.chosen[index]).float(),
            torch.from_numpy(self.next_cells[index]).float(),
            torch.from_numpy(self.next_rewards[index]),
            torch.from_numpy(self.next_usable[index]),
        )


def train(
    steps: int,
    output: Path,
    log: Path | None = None,
    seed: int = 42,
    hidden: int = 256,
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
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = make_placement_env()
    base = env.unwrapped
    n_actions = env.action_space.n
    n_cells = base.height * base.width

    network = make_network(n_cells, hidden)
    target_network = make_network(n_cells, hidden)
    target_network.load_state_dict(network.state_dict())
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    loss_fn = nn.SmoothL1Loss()

    buffer = ReplayBuffer(buffer_size, n_actions, n_cells)
    validation_seeds = range(TRAIN_SEED_OFFSET - eval_games, TRAIN_SEED_OFFSET)
    best_validation = -1.0

    log_file = log_writer = None
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log_file = log.open("w", newline="", encoding="utf-8")
        log_writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
        log_writer.writeheader()

    episode = 0
    observation, info = env.reset(seed=TRAIN_SEED_OFFSET + episode)
    cells, rewards, usable = candidate_boards(env, observation, info["action_mask"])
    episode_pieces = 0
    recent_pieces: deque = deque(maxlen=20)

    for step in range(1, steps + 1):
        progress = min(1.0, step / (exploration_fraction * steps))
        epsilon = 1.0 + progress * (exploration_final_eps - 1.0)

        had_usable = bool(usable.any())
        if had_usable and rng.random() < epsilon:
            action = int(rng.choice(np.flatnonzero(usable)))
        else:
            scores = placement_scores(network, cells, rewards)
            action = pick_action(scores, usable, info["action_mask"])

        chosen = cells[action].copy()
        observation, _, terminated, truncated, info = env.step(action)
        episode_pieces += 1

        if terminated:
            next_cells = np.zeros((n_actions, n_cells), dtype=np.uint8)
            next_rewards = np.zeros(n_actions, dtype=np.float32)
            next_usable = np.zeros(n_actions, dtype=bool)
        else:
            next_cells, next_rewards, next_usable = candidate_boards(
                env, observation, info["action_mask"]
            )
        # A forced losing move has no real board to learn from; the step before
        # it already recorded that nothing usable was left.
        if had_usable:
            buffer.add(chosen, next_cells, next_rewards, next_usable)
        cells, rewards, usable = next_cells, next_rewards, next_usable

        if terminated or truncated or episode_pieces >= max_episode_pieces:
            recent_pieces.append(episode_pieces)
            episode += 1
            observation, info = env.reset(seed=TRAIN_SEED_OFFSET + episode)
            cells, rewards, usable = candidate_boards(env, observation, info["action_mask"])
            episode_pieces = 0

        if step >= learning_starts and buffer.count >= batch_size:
            b_chosen, b_next, b_rewards, b_usable = buffer.sample(rng, batch_size)
            with torch.no_grad():
                next_values = target_network(b_next).squeeze(-1)
                next_scores = b_rewards + GAMMA * next_values
                next_scores = next_scores.masked_fill(~b_usable, -torch.inf)
                target = next_scores.max(dim=1).values
                # Nothing usable on offer means the next move ends the game.
                target = torch.where(torch.isinf(target), GAME_OVER_REWARD, target)

            prediction = network(b_chosen).squeeze(-1)
            loss = loss_fn(prediction, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 10.0)
            optimizer.step()

            if step % target_update_interval == 0:
                target_network.load_state_dict(network.state_dict())

        if step % eval_interval == 0 or step == steps:
            validation = greedy_pieces(network, validation_seeds, max_episode_pieces)
            mean_recent = float(np.mean(recent_pieces)) if recent_pieces else 0.0
            saved = validation >= best_validation
            if saved:
                best_validation = validation
                save(network, n_cells, hidden, output)
            print(
                f"step {step:>7}  eps {epsilon:.2f}  episodes {episode:>5}  "
                f"train pieces {mean_recent:7.1f}  "
                f"validation pieces {validation:7.1f}{'  (saved)' if saved else ''}",
                flush=True,
            )
            if log_writer is not None:
                log_writer.writerow(
                    {
                        "step": step,
                        "epsilon": round(epsilon, 4),
                        "episodes": episode,
                        "train_pieces": round(mean_recent, 1),
                        "validation_pieces": round(validation, 1),
                        "saved": saved,
                    }
                )
                log_file.flush()

    env.close()
    if log_file is not None:
        log_file.close()
    print(f"Best validation pieces: {best_validation:.1f}. Model saved to {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("models/board_dqn.pt"))
    parser.add_argument("--log", type=Path, help="CSV file for the training curve")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.steps, args.output, log=args.log, seed=args.seed, hidden=args.hidden)
