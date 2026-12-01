"""Performance metrics tracking and Matplotlib visualization generator."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class GameMetrics:
    """Comprehensive end-of-game performance metrics."""
    mode: str  # "HUMAN" or "AI" or "AI+QL"
    total_score: int
    pellets_collected: int
    total_pellets: int
    total_moves: int
    survival_time_sec: float
    deaths: int
    avg_decision_time_ms: float
    exploration_pct: float
    successful_evasions: int
    won: bool
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class AnalyticsTracker:
    """Stores game records, computes Human vs AI comparisons, and plots Matplotlib graphs."""

    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.history_path = os.path.join(self.output_dir, "session_history.json")
        self.records: List[GameMetrics] = []
        self._load_history()

    def _load_history(self) -> None:
        if not os.path.exists(self.history_path):
            return
        try:
            with open(self.history_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                for item in raw:
                    self.records.append(GameMetrics(**item))
        except (OSError, ValueError, TypeError):
            pass

    def add_record(self, metrics: GameMetrics) -> None:
        self.records.append(metrics)
        self._save_history()

    def clear_history(self) -> None:
        self.records.clear()
        self._save_history()

    def _save_history(self) -> None:
        try:
            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump([asdict(r) for r in self.records], f, indent=2)
        except OSError:
            pass

    def get_overview_stats(self) -> Dict[str, float]:
        """Compute aggregate real statistics across recorded games."""
        if not self.records:
            return {
                "total_games": 0.0,
                "avg_score": 0.0,
                "avg_survival": 0.0,
                "ai_success_rate": 0.0,
                "avg_pellets": 0.0,
                "avg_deaths": 0.0,
                "avg_exploration": 0.0,
                "avg_decision_ms": 0.0,
                "ghost_avoidance_rate": 0.0,
            }
        ai_runs = self.get_by_mode(is_human=False)
        wins = sum(1 for r in ai_runs if r.won)
        ai_success = (100.0 * wins / len(ai_runs)) if ai_runs else 0.0
        total_evasions = sum(r.successful_evasions for r in ai_runs)
        total_deaths = sum(r.deaths for r in ai_runs)
        avoid_rate = (
            (100.0 * total_evasions / (total_evasions + total_deaths))
            if (total_evasions + total_deaths) > 0
            else 0.0
        )
        return {
            "total_games": float(len(self.records)),
            "avg_score": float(np.mean([r.total_score for r in self.records])),
            "avg_survival": float(np.mean([r.survival_time_sec for r in self.records])),
            "ai_success_rate": ai_success,
            "avg_pellets": float(np.mean([r.pellets_collected for r in self.records])),
            "avg_deaths": float(np.mean([r.deaths for r in self.records])),
            "avg_exploration": float(np.mean([r.exploration_pct for r in ai_runs])) if ai_runs else 0.0,
            "avg_decision_ms": float(np.mean([r.avg_decision_time_ms for r in ai_runs])) if ai_runs else 0.0,
            "ghost_avoidance_rate": avoid_rate,
        }

    def get_algorithm_comparison(self) -> Dict[str, Dict[str, float]]:
        """Aggregate real performance grouped by algorithm mode."""
        groups: Dict[str, List[GameMetrics]] = {
            "Random": [r for r in self.records if r.mode == "RANDOM"],
            "A* Only": [r for r in self.records if r.mode == "ASTAR"],
            "POMDP AI": [r for r in self.records if r.mode in ("AI", "POMDP")],
            "POMDP+QL": [r for r in self.records if r.mode in ("AI+QL", "POMDP+QL")],
        }
        out: Dict[str, Dict[str, float]] = {}
        for name, items in groups.items():
            if not items:
                out[name] = {"count": 0.0, "score": 0.0, "pellets": 0.0, "survival": 0.0, "win_rate": 0.0}
            else:
                out[name] = {
                    "count": float(len(items)),
                    "score": float(np.mean([x.total_score for x in items])),
                    "pellets": float(np.mean([x.pellets_collected for x in items])),
                    "survival": float(np.mean([x.survival_time_sec for x in items])),
                    "win_rate": 100.0 * sum(1 for x in items if x.won) / len(items),
                }
        return out

    def get_by_mode(self, is_human: bool) -> List[GameMetrics]:
        if is_human:
            return [r for r in self.records if r.mode == "HUMAN"]
        return [r for r in self.records if r.mode != "HUMAN"]

    def get_comparison_summary(self) -> Optional[Dict[str, str]]:
        if not self.records:
            return None
        human_runs = self.get_by_mode(is_human=True)
        ai_runs = self.get_by_mode(is_human=False)

        h_score = float(np.mean([r.total_score for r in human_runs])) if human_runs else 0.0
        a_score = float(np.mean([r.total_score for r in ai_runs])) if ai_runs else 0.0
        h_surv = float(np.mean([r.survival_time_sec for r in human_runs])) if human_runs else 0.0
        a_surv = float(np.mean([r.survival_time_sec for r in ai_runs])) if ai_runs else 0.0
        a_exp = float(np.mean([r.exploration_pct for r in ai_runs])) if ai_runs else 0.0
        a_ev = float(np.mean([r.successful_evasions for r in ai_runs])) if ai_runs else 0.0

        line1 = (
            f"Human ({len(human_runs)}): {h_score:.0f}pts/{h_surv:.1f}s | "
            f"AI ({len(ai_runs)}): {a_score:.0f}pts/{a_surv:.1f}s"
        )
        line2 = f"AI Avg Exploration: {a_exp:.1f}% | Avg Ghost Evasions: {a_ev:.1f}"
        return {
            "line1": line1,
            "line2": line2,
            "human_count": str(len(human_runs)),
            "ai_count": str(len(ai_runs)),
            "human_avg_score": f"{h_score:.1f}",
            "ai_avg_score": f"{a_score:.1f}",
            "human_avg_time": f"{h_surv:.1f}s",
            "ai_avg_time": f"{a_surv:.1f}s",
            "ai_avg_explore": f"{a_exp:.1f}%",
            "ai_avg_evasions": f"{a_ev:.1f}",
        }

    def generate_performance_graphs(self, filename: str = "performance_summary.png") -> str:
        """Generate a 2x2 dark-themed Matplotlib analytics figure and return its path."""
        os.makedirs(self.output_dir, exist_ok=True)
        out_path = os.path.join(self.output_dir, filename)

        if not self.records:
            return out_path

        plt.style.use("dark_background")
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=130)
        fig.patch.set_facecolor("#0b0f19")
        fig.suptitle(
            "Partially Observable AI Pac-Man — Performance Analytics",
            fontsize=15,
            fontweight="bold",
            color="#e2e8f0",
            y=0.97,
        )

        runs = [f"#{i+1}\n{r.mode}" for i, r in enumerate(self.records)]
        x = np.arange(len(self.records))
        scores = [r.total_score for r in self.records]
        pellets = [r.pellets_collected for r in self.records]
        surv_times = [r.survival_time_sec for r in self.records]
        explore_pcts = [r.exploration_pct for r in self.records]
        dec_times = [r.avg_decision_time_ms for r in self.records]
        evasions = [r.successful_evasions for r in self.records]

        for ax in axes.flat:
            ax.set_facecolor("#121826")
            ax.grid(True, linestyle="--", alpha=0.22, color="#64748b")
            for spine in ax.spines.values():
                spine.set_color("#334155")

        # 1. Total Score & Pellets Collected per Run
        ax1 = axes[0, 0]
        ax1.bar(x - 0.18, scores, width=0.35, color="#38bdf8", label="Score")
        ax1_twin = ax1.twinx()
        ax1_twin.bar(x + 0.18, pellets, width=0.35, color="#facc15", label="Pellets")
        ax1.set_title("Score & Pellets Collected per Game", color="#f8fafc", fontsize=11)
        ax1.set_xticks(x)
        ax1.set_xticklabels(runs, fontsize=8)
        ax1.set_xlim(-0.6, max(0.6, len(x) - 0.4))
        ax1.set_ylabel("Score", color="#38bdf8")
        ax1_twin.set_ylabel("Pellets", color="#facc15")
        ax1_twin.spines["top"].set_visible(False)

        # 2. Survival Time & Exploration %
        ax2 = axes[0, 1]
        ax2.plot(x, surv_times, marker="o", linewidth=2.2, color="#22c55e", label="Survival (s)")
        ax2_twin = ax2.twinx()
        ax2_twin.plot(x, explore_pcts, marker="s", linewidth=2.2, linestyle="--", color="#a855f7", label="Exploration (%)")
        ax2.set_title("Survival Time & Maze Exploration %", color="#f8fafc", fontsize=11)
        ax2.set_xticks(x)
        ax2.set_xticklabels(runs, fontsize=8)
        ax2.set_xlim(-0.5, max(0.5, len(x) - 0.5))
        ax2.set_ylabel("Survival Time (s)", color="#22c55e")
        ax2_twin.set_ylabel("Explored (%)", color="#a855f7")
        ax2_twin.set_ylim(0, 108)

        # 3. AI Decision Latency & Successful Ghost Evasions
        ax3 = axes[1, 0]
        ax3.bar(x - 0.18, evasions, width=0.35, color="#fb923c", label="Ghost Evasions")
        ax3_twin = ax3.twinx()
        ax3_twin.plot(x + 0.18, dec_times, marker="^", linewidth=2.0, color="#22d3ee", label="Decision Time (ms)")
        ax3.set_title("Ghost Evasions & Avg Decision Time (ms)", color="#f8fafc", fontsize=11)
        ax3.set_xticks(x)
        ax3.set_xticklabels(runs, fontsize=8)
        ax3.set_xlim(-0.6, max(0.6, len(x) - 0.4))
        ax3.set_ylabel("Successful Evasions", color="#fb923c")
        ax3_twin.set_ylabel("Decision Time (ms)", color="#22d3ee")

        # 4. Human vs AI Comparison Summary
        ax4 = axes[1, 1]
        human_runs = self.get_by_mode(is_human=True)
        ai_runs = self.get_by_mode(is_human=False)
        categories = ["Avg Score\n(/10)", "Pellets", "Survival\n(s)", "Explore\n(%)", "Evasions"]
        cx = np.arange(len(categories))

        def _vec(group: List[GameMetrics]) -> List[float]:
            if not group:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            return [
                float(np.mean([g.total_score for g in group])) / 10.0,
                float(np.mean([g.pellets_collected for g in group])),
                float(np.mean([g.survival_time_sec for g in group])),
                float(np.mean([g.exploration_pct for g in group])),
                float(np.mean([g.successful_evasions for g in group])),
            ]

        h_vec = _vec(human_runs)
        a_vec = _vec(ai_runs)
        ax4.bar(cx - 0.18, h_vec, width=0.35, color="#f472b6", label=f"Human (n={len(human_runs)})")
        ax4.bar(cx + 0.18, a_vec, width=0.35, color="#38bdf8", label=f"AI (n={len(ai_runs)})")
        ax4.set_title("Human vs AI Average Performance", color="#f8fafc", fontsize=11)
        ax4.set_xticks(cx)
        ax4.set_xticklabels(categories, fontsize=8)
        ax4.legend(loc="upper right", fontsize=8, frameon=False)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_path, facecolor=fig.get_facecolor())
        plt.close(fig)
        return out_path
