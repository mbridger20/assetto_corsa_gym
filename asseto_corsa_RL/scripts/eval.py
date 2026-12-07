"""Phase 5 eval: load a SAC checkpoint, drive one lap deterministically, report success metrics,
and plot lateral error vs progress next to the baseline.

    python scripts/eval.py runs/<run>/model/best_reward
    python scripts/eval.py runs/<run>/model/checkpoints/step_00100000 --baseline runs/baseline_<time>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from acrl_indy.config import load_config  # noqa: E402
from acrl_indy.envs import make_env  # noqa: E402
from acrl_indy.metrics import format_metrics  # noqa: E402
from acrl_indy.paths import RUNS, add_upstream_to_path  # noqa: E402
from acrl_indy.rollout import run_lap, save_outputs  # noqa: E402
from acrl_indy.train import pick_device  # noqa: E402
from acrl_indy.session import check_session  # noqa: E402


def latest_baseline():
    runs = sorted(RUNS.glob("baseline_*/trace.csv"))
    return runs[-1].parent if runs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path, help="dir containing policy_net.pth")
    ap.add_argument("--config", default=None, help="defaults to the run's saved config.yml")
    ap.add_argument("--baseline", type=Path, default=None, help="baseline run dir (default: latest)")
    ap.add_argument("--timing", choices=("flying", "reference"), default="flying",
                    help="default: an untimed out lap followed by one start/finish-to-start/finish lap")
    ap.add_argument("--track-limits-only", action="store_true",
                    help="allow on-track line deviations during a flying lap; still score tracking accuracy separately")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_intermixed_args()
    if args.track_limits_only and args.timing != "flying":
        ap.error("--track-limits-only requires --timing flying")

    run_dir = next((p for p in [args.model_dir, *args.model_dir.parents] if (p / "config.yml").exists()), None)
    cfg = load_config(args.config or (run_dir / "config.yml" if run_dir else None), args.overrides)
    cfg.AssettoCorsa.max_episode_py_time = max(cfg.AssettoCorsa.max_episode_py_time, cfg.eval.max_time_s)
    if args.track_limits_only:
        cfg.AssettoCorsa.enable_out_of_track_termination = True
        cfg.AssettoCorsa.use_ac_out_of_track = True
    check_session(cfg)

    add_upstream_to_path()
    from discor.algorithm.eval import EvalAlgorithm

    suffix = "_track_limits" if args.track_limits_only else ""
    out = args.model_dir / f"eval_{args.timing}{suffix}"
    env = make_env(cfg, out / "env")
    try:
        if args.track_limits_only:
            env.lat_limit = float("inf")
            print("Lap-time evaluation: on-track line deviations do not stop the car.")
            print("AC track limits remain enforced; tracking criteria are scored separately.")
        algo = EvalAlgorithm(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0],
                             device=pick_device(cfg.device), policy_hidden_units=list(cfg.SAC.policy_hidden_units))
        algo.load_models(str(args.model_dir))

        def policy(obs, state):
            action, _ = algo.exploit(obs)
            return action, None

        trace, m = run_lap(env, policy, cfg.eval.max_time_s, timing_mode=args.timing)
        m["evaluation_goal"] = "valid_lap_time" if args.track_limits_only else "tracking_accuracy"
        m["tracking_success"] = int(m["success"])
        m["lateral_termination_m"] = None if args.track_limits_only else env.lat_limit
        m["timing_success"] = int(args.timing == "flying" and m.get("lap_completed", 0)
                                  and m.get("lap_valid", False) and m.get("oot_events", 0) == 0)
        base_dir = args.baseline or (latest_baseline() if args.timing == "reference" else None)
        compare = ("baseline", pd.read_csv(base_dir / "trace.csv")) if base_dir else None
        save_outputs(out, trace, m, "SAC", compare=compare)
        formatted = format_metrics(m)
        if args.track_limits_only:
            formatted = formatted.replace("OVERALL", "TRACKING")
        print(f"\nResult ({m['termination_reason']}):\n{formatted}\nSaved {out}"
              + (f" (compared with {base_dir})" if base_dir else " (no baseline found to compare)"))
        if args.timing == "flying":
            if m["lap_time_s"] is not None:
                elapsed = float(m["lap_time_s"])
                minutes = int(elapsed // 60)
                label = "Flying lap" if m["lap_valid"] else "Flying lap (AC marked invalid)"
                print(f"{label}: {minutes}:{elapsed % 60:06.3f} ({elapsed:.3f} seconds)")
                print(f"Timing source: {m['timing_source']}; warm-up excluded.")
            else:
                print("No completed flying-lap time: the attempt ended before both crossings.")
            print(f"Valid flying lap: {'PASS' if m['timing_success'] else 'FAIL'}; "
                  f"tracking criteria: {'PASS' if m['tracking_success'] else 'FAIL'}")
        else:
            elapsed = float(m["wall_time_s"])
            label = "Completed lap-distance time (from reset)" if m["lap_completed"] else "Incomplete lap; elapsed time"
            print(f"{label}: {int(elapsed // 60)}:{elapsed % 60:06.3f} ({elapsed:.3f} seconds)")
        goal_success = m["timing_success"] if args.track_limits_only else m["success"]
        sys.exit(0 if goal_success else 1)
    finally:
        env.close()


if __name__ == "__main__":
    main()
