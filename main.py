"""Entry point for Partially Observable AI Pac-Man."""

from __future__ import annotations

import argparse
import os
import sys

from config import DEFAULT_OBSERVATION_RADIUS, AIConfig
from game import PacManGame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Partially Observable AI Pac-Man (Bayesian Belief + A* + Optional Q-Learning)"
    )
    parser.add_argument(
        "--mode",
        choices=["ai", "human"],
        default="ai",
        help="Initial game mode (default: ai)",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=DEFAULT_OBSERVATION_RADIUS,
        help=f"Partial observation radius in tiles (default: {DEFAULT_OBSERVATION_RADIUS})",
    )
    parser.add_argument("--no-los", action="store_true", help="Disable wall line-of-sight occlusion")
    parser.add_argument("--no-belief", action="store_true", help="Disable Bayesian belief tracking")
    parser.add_argument("--no-astar", action="store_true", help="Disable A* pathfinding")
    parser.add_argument("--q-learning", action="store_true", help="Enable Q-Learning module")
    parser.add_argument("--no-sound", action="store_true", help="Disable synthesized sound effects")
    parser.add_argument(
        "--page",
        choices=["overview", "simulation", "brain", "belief", "path", "analytics", "settings", "about"],
        default="overview",
        help="Initial UI page (default: overview)",
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="Run N headless AI evaluation games and export Matplotlib graphs",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "outputs")

    ai_config = AIConfig(
        observation_radius=max(2, args.radius),
        use_line_of_sight=not args.no_los,
        use_belief_state=not args.no_belief,
        use_astar=not args.no_astar,
        use_q_learning=args.q_learning,
        show_ai_overlay=True,
    )

    if args.benchmark > 0:
        game = PacManGame(
            headless=True,
            initial_mode="AI",
            sound_enabled=False,
            ai_config=ai_config,
            output_dir=output_dir,
        )
        print(f"Running {args.benchmark} headless AI evaluation games...")
        for i in range(1, args.benchmark + 1):
            metrics = game.run_headless_episode(max_seconds=90.0)
            print(
                f"Game {i}/{args.benchmark} [{metrics.mode}]: "
                f"Score={metrics.total_score}, Pellets={metrics.pellets_collected}/{metrics.total_pellets}, "
                f"Time={metrics.survival_time_sec:.1f}s, Deaths={metrics.deaths}, "
                f"Explore={metrics.exploration_pct:.1f}%, Evasions={metrics.successful_evasions}, "
                f"AvgDec={metrics.avg_decision_time_ms:.2f}ms, Won={metrics.won}"
            )
        graph_path = game.analytics.generate_performance_graphs()
        print(f"Saved Matplotlib performance graphs to: {graph_path}")
        return 0

    game = PacManGame(
        headless=False,
        initial_mode=args.mode.upper(),
        sound_enabled=not args.no_sound,
        ai_config=ai_config,
        output_dir=output_dir,
        initial_page=args.page,
    )
    game.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
