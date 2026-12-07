"""Analyze a running trainer without connecting to the game; --watch refreshes plots."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from acrl_indy.centerline import Centerline
from acrl_indy.config import repo_path, load_config, reference_config
from acrl_indy.paths import RUNS


def window_metrics(frame):
    return {"episodes": len(frame), "mean_reward": float(frame.ep_reward.mean()),
            "median_reward": float(frame.ep_reward.median()),
            "mean_progress_m": float(frame.progress_m.mean()),
            "median_progress_m": float(frame.progress_m.median()),
            "max_progress_m": float(frame.progress_m.max()),
            "weighted_lat_rms_m": float(np.sqrt((frame.lat_rms**2 * frame.ep_steps).sum()
                                                / frame.ep_steps.sum())),
            "mean_episode_speed_kmh": float(frame.speed_mean.mean() * 3.6),
            "instant_failures": int((frame.ep_steps <= 2).sum()),
            "completed_laps": int(frame.lap_completed.sum())}


def analyze(run):
    cfg = load_config(run / "config.yml")
    reference = reference_config(cfg)
    line_label = "Racing line" if reference["kind"] == "racing_line" else "Centerline"
    data = pd.read_csv(run / "summary.csv").dropna(subset=["step", "progress_m", "lat_rms"])
    if data.empty:
        raise ValueError("No completed episodes yet")
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    recent = data.tail(50)
    report = {"snapshot_time_local": datetime.now().isoformat(timespec="seconds"),
              "run": run.name, "reference_kind": reference["kind"], "total_steps": int(data.step.iloc[-1]),
              "episodes_in_this_run": len(data), "total_completed_laps": int(data.lap_completed.sum()),
              "first_50": window_metrics(data.head(50)), "latest_50": window_metrics(recent)}
    if len(data) >= 100:
        report["previous_50"] = window_metrics(data.iloc[-100:-50])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, field, title in zip(axes.flat, ["ep_reward", "progress_m", "lat_rms", "speed_mean"],
                                ["Episode reward", "Uninterrupted progress (m)",
                                 f"{line_label} RMS error (m)", "Mean episode speed (km/h)"]):
        series = data[field] * (3.6 if field == "speed_mean" else 1)
        ax.scatter(data.step, series, s=8, alpha=.3, label="episode")
        ax.plot(data.step, series.rolling(50, min_periods=1).mean(), label="50-episode mean")
        if field == "progress_m":
            ax.plot(data.step, series.cummax(), color="green", label="best so far")
        if field == "lat_rms":
            ax.axhline(1, color="green", ls="--", label="1 m target")
        ax.set(title=title, xlabel="Total training steps")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"{run.name} — snapshot at {report['snapshot_time_local']}")
    fig.tight_layout()
    fig.savefig(out / "training_trends.png", dpi=130)
    plt.close(fig)

    # ep_count indexes the chronological telemetry files and includes the initial
    # reset row (which has positions but no wrapper reward/lateral fields).
    files = sorted((run / "laps").glob("*_states.parquet"))
    cl = Centerline.from_csv(repo_path(reference["file"]))
    best = data.loc[data.progress_m.idxmax()]
    columns = ["world_position_x", "world_position_y", "lateral_error", "progress_m", "speed"]
    inspected = {}
    for label, row in [("best", best), ("latest", data.iloc[-1])]:
        index = int(row.ep_count) - 1
        if index >= len(files):
            continue
        trace = pd.read_parquet(files[index], columns=columns)
        valid = trace.dropna(subset=["lateral_error", "progress_m"])
        start = trace.iloc[0]
        start_s, start_lat, _ = cl.project((start.world_position_x, start.world_position_y))
        inspected[label] = {"episode": int(row.episode), "progress_m": float(row.progress_m),
                            "lap_fraction": float(row.progress_m / cl.length),
                            "lat_rms_m": float(row.lat_rms), "start_reference_s_m": float(start_s),
                            "start_lateral_m": float(start_lat),
                            "end_lateral_m": float(valid.lateral_error.iloc[-1]),
                            "within_1m_percent": float((valid.lateral_error.abs() < 1).mean() * 100)}
        if label == "best":
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].plot(cl.pts[:, 0], cl.pts[:, 1], color="0.7", label=f"target {line_label.lower()}")
            axes[0].plot(trace.world_position_x, trace.world_position_y, lw=1, label="driven path")
            axes[0].scatter(start.world_position_x, start.world_position_y, c="green", label="start")
            axes[0].scatter(trace.world_position_x.iloc[-1], trace.world_position_y.iloc[-1], c="red", label="end")
            axes[0].set_aspect("equal")
            lap_status = "lap completed" if row.lap_completed else "no completed lap"
            axes[0].set_title(f"Best episode: {row.progress_m:.0f} m; {lap_status}")
            axes[0].legend()
            axes[1].plot(valid.progress_m, valid.lateral_error, lw=.8)
            axes[1].axhspan(-1, 1, alpha=.15, color="green", label="within 1 m")
            for limit in (-cfg.reward.lateral_termination_m, cfg.reward.lateral_termination_m):
                axes[1].axhline(limit, color="red", ls="--")
            axes[1].set(xlabel="Episode progress (m)", ylabel=f"Signed distance from {line_label.lower()} (m)")
            axes[1].legend()
            fig.tight_layout()
            fig.savefig(out / "best_episode_line.png", dpi=130)
            plt.close(fig)
    report["trajectory_checks"] = inspected
    bad_starts = []
    for _, row in recent[recent.ep_steps <= 2].iterrows():
        index = int(row.ep_count) - 1
        if index < len(files):
            start = pd.read_parquet(files[index], columns=columns).iloc[0]
            _, lat, _ = cl.project((start.world_position_x, start.world_position_y))
            bad_starts.append({"episode": int(row.episode), "start_lateral_m": float(lat),
                               "outside_termination_limit": bool(abs(lat) > cfg.reward.lateral_termination_m)})
    report["recent_instant_failure_starts"] = bad_starts
    report["recovery_checkpoints"] = [json.loads(p.read_text()) for p in
                                      sorted((run / "model").glob("recovery_*/training_state.json"))
                                      if not (p.parent / "INCOMPLETE").exists()]
    temporary = out / "metrics_snapshot.json.tmp"
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(out / "metrics_snapshot.json")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", help="run directory; default: newest run with summary.csv")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="refresh the same run repeatedly")
    args = parser.parse_args()
    if args.watch is not None and args.watch < 1:
        parser.error("--watch must be at least one second")
    run = Path(args.run) if args.run else next(
        (p for p in sorted(RUNS.glob("*_sac"), reverse=True) if (p / "summary.csv").exists()), None)
    if run is None:
        parser.error("No training summaries found")
    try:
        while True:
            try:
                analyze(run)
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                if not args.watch:
                    raise
                print(f"Snapshot unavailable while files update: {exc}", flush=True)
            if not args.watch:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass  # This observer never stops or acquires the trainer's controls.


if __name__ == "__main__":
    main()
