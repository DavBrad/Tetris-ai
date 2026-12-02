"""Evaluate the feature-based agents on the same seeds as the other evaluators.

Episode i uses seed (--seed + i), matching evaluate_dqn.py and
evaluate_random.py, so mean pieces placed is directly comparable.

    python evaluate_features.py --agent heuristic --episodes 1000
    python evaluate_features.py --agent learned --model models/feature_dqn.pt

These agents can survive far longer than the raw-board DQNs, so each game is
stopped after --max-pieces placements and reported as "capped".
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

from environment import make_placement_env
from evaluate_random import EpisodeResult, format_summary, write_results


def load_agent(agent: str, model: Path | None):
    if agent == "heuristic":
        from heuristic_agent import HeuristicAgent

        return HeuristicAgent()

    import torch

    torch.set_num_threads(1)
    if agent == "board":
        from board_dqn_train import BoardDQNAgent

        return BoardDQNAgent.load(model)

    from feature_dqn_train import FeatureDQNAgent

    return FeatureDQNAgent.load(model)


def run_episodes(job: tuple[str, Path | None, list[int], int, int]) -> list[EpisodeResult]:
    agent_name, model, episodes, base_seed, max_pieces = job
    agent = load_agent(agent_name, model)
    env = make_placement_env()
    results = []
    for episode in episodes:
        seed = base_seed + episode
        observation, info = env.reset(seed=seed)
        total_return, lines_cleared, pieces_placed = 0.0, 0, 0
        terminated = truncated = False
        while not (terminated or truncated) and pieces_placed < max_pieces:
            action = agent.act(env, observation, info)
            observation, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)
            lines_cleared += int(info["lines_cleared"])
            pieces_placed += 1
        results.append(
            EpisodeResult(
                episode=episode,
                seed=seed,
                total_return=total_return,
                lines_cleared=lines_cleared,
                pieces_placed=pieces_placed,
                terminated=terminated,
                truncated=truncated,
                capped=not (terminated or truncated),
            )
        )
    env.close()
    return results


def evaluate(
    agent: str,
    model: Path | None,
    episodes: int,
    base_seed: int,
    max_pieces: int,
    workers: int,
) -> list[EpisodeResult]:
    workers = max(1, min(workers, episodes))
    jobs = [
        (agent, model, list(range(worker, episodes, workers)), base_seed, max_pieces)
        for worker in range(workers)
    ]
    if workers == 1:
        chunks = [run_episodes(jobs[0])]
    else:
        with Pool(workers) as pool:
            chunks = pool.map(run_episodes, jobs)
    return sorted((r for chunk in chunks for r in chunk), key=lambda r: r.episode)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=["heuristic", "learned", "board"], required=True)
    parser.add_argument("--model", type=Path, default=Path("models/feature_dqn.pt"))
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pieces", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate(
        args.agent, args.model, args.episodes, args.seed, args.max_pieces, args.workers
    )
    if args.output is not None:
        write_results(results, args.output)
        print(f"Wrote results to {args.output}")
    print(format_summary(results))


if __name__ == "__main__":
    main()
