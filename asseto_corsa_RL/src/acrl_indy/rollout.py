"""One-lap rollout shared by the baseline and eval: per-step trace + success metrics + plots."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd


def run_lap(env, policy, max_time_s, absolute_actions_fn=None, log_every=125, timing_mode="reference"):
    """policy(obs, state) -> action passed to env.set_actions. Runs until the lap is completed,
    the episode ends, or max_time_s of env steps. Returns (trace DataFrame, metrics dict)."""
    if timing_mode == "flying":
        return run_flying_lap(env, policy, max_time_s, log_every=log_every)
    if timing_mode != "reference":
        raise ValueError("timing_mode must be reference or flying")
    obs = env.reset()
    dt = 1.0 / env.ctrl_rate
    rows, info, done, steps = [], {}, False, 0
    max_steps = int(max_time_s / dt)
    t0 = time.time()
    while not done and steps < max_steps:
        action, extra = policy(obs, env.state)
        env.set_actions(action)
        obs, reward, done, info = env.step(None)
        st = env.state
        rows.append({
            "t": steps * dt, "progress_m": info["progress_m"], "s": info["reference_s"],
            "lateral_error": info["lateral_error"], "speed_kmh": st["speed"] * 3.6,
            "steer_cmd": float(env.current_actions[0]), "pedal_cmd": float(env.current_actions[1]),
            "brake_cmd": float(env.current_actions[2]), "out_of_track": int(st.get("out_of_track", 0)),
            "x": st["world_position_x"], "y": st["world_position_y"], "reward": reward, **(extra or {}),
            "steer_rate_deg_s": st["steer_rate_deg_s"],
        })
        steps += 1
        if steps % log_every == 0:
            print(f"  t={steps * dt:6.1f}s  progress={info['progress_m']:7.1f} m  lat={info['lateral_error']:+.2f} m  "
                  f"v={st['speed'] * 3.6:5.1f} km/h")
        if info.get("lap_completed"):
            break
    metrics = env.tracker.metrics()
    metrics["termination_reason"] = info.get("termination_reason", "lap_completed" if info.get("lap_completed")
                                             else ("time_limit" if steps >= max_steps else "done"))
    metrics["wall_time_s"] = time.time() - t0
    metrics["reference_kind"] = env.reference_kind
    metrics["timing_mode"] = "reference"
    metrics["lap_distance_time_s"] = metrics["wall_time_s"] if metrics["lap_completed"] else None
    metrics["lap_time_s"] = None
    try:
        env.recover_car()
    except Exception:
        pass
    env.close()
    return pd.DataFrame(rows), metrics


def run_flying_lap(env, policy, max_time_s, log_every=125):
    """Drive an out lap, then time exactly one start/finish-to-start/finish lap.

    Out-lap samples are retained in trace.csv but excluded from scored lap metrics.
    Failure, discontinuous telemetry or timeout never produces a completed lap time.
    The environment's training/reference-distance termination is restored afterward.
    """
    from .lap_timing import FlyingLapTimer
    from .metrics import EpisodeTracker, LAT_RMS_LIMIT, LAT_MAX_LIMIT

    original_termination = env.terminate_on_reference_lap
    env.terminate_on_reference_lap = False
    t0 = time.perf_counter()
    rows, info, steps = [], {}, 0
    timed = EpisodeTracker(float("inf"))  # finish is determined by the physical line
    max_steps = int(max_time_s * env.ctrl_rate)
    try:
        obs = env.reset()
        t0 = time.perf_counter()
        timer = FlyingLapTimer(env.state, env.track_length)
        previous_progress = 0.0
        print("Out lap: drive to start/finish. The flying-lap timer has not started.")
        while steps < max_steps:
            action, extra = policy(obs, env.state)
            env.set_actions(action)
            obs, reward, done, info = env.step(None)
            state = env.state
            event = timer.update(state)
            if event == "start":
                print("START/FINISH CROSSED: flying-lap timer started.")
            lap_progress = timer.progress_fraction * env.cl.length if timer.started else 0.0
            if timer.started:
                timed.add(lap_progress - previous_progress, info["lateral_error"],
                          bool(state.get("out_of_track", 0)), state.get("speed", 0.0))
                previous_progress = lap_progress
            rows.append({
                "t": timer.elapsed_s, "elapsed_from_reset_s": time.perf_counter() - t0,
                "phase": "timed_lap" if timer.started else "out_lap",
                "progress_m": lap_progress, "total_reference_progress_m": info["progress_m"],
                "s": info["reference_s"], "normalized_spline_position": state["NormalizedSplinePosition"],
                "lateral_error": info["lateral_error"], "speed_kmh": state["speed"] * 3.6,
                "steer_cmd": float(env.current_actions[0]), "pedal_cmd": float(env.current_actions[1]),
                "brake_cmd": float(env.current_actions[2]), "out_of_track": int(state.get("out_of_track", 0)),
                "x": state["world_position_x"], "y": state["world_position_y"], "reward": reward,
                "steer_rate_deg_s": state["steer_rate_deg_s"], **(extra or {}),
            })
            steps += 1
            if event == "finish":
                print("START/FINISH CROSSED AGAIN: flying lap completed.")
                break
            if timer.invalid_reason or done:
                break
            if log_every and steps % log_every == 0:
                label = f"flying lap {timer.elapsed_s:.1f}s" if timer.started else "out lap (untimed)"
                print(f"  {label}  progress={lap_progress:.0f} m  speed={state['speed'] * 3.6:.1f} km/h")
        metrics = timed.metrics()
        metrics["lap_completed"] = int(timer.finished)
        metrics["lap_started"] = timer.started
        metrics["lap_time_s"] = timer.lap_time_s
        metrics["timing_mode"] = "flying"
        metrics["timing_source"] = timer.timing_source
        metrics["lap_valid"] = bool(timer.finished and not timer.lap_invalidated)
        metrics["success"] = int(timer.finished and metrics["lap_valid"]
                                 and metrics["lap_lat_rms"] < LAT_RMS_LIMIT
                                 and metrics["lap_lat_max"] < LAT_MAX_LIMIT and metrics["oot_events"] == 0)
        metrics["wall_time_s"] = time.perf_counter() - t0  # whole attempt, including the out lap
        metrics["reference_kind"] = env.reference_kind
        metrics["termination_reason"] = ("flying_lap_completed" if timer.finished else
                                          timer.invalid_reason or info.get("termination_reason") or
                                          ("time_limit" if steps >= max_steps else "done"))
        if not timer.started and not timer.invalid_reason:
            metrics["termination_reason"] = "before_start_line_" + metrics["termination_reason"]
        try:
            env.recover_car()
        except Exception:
            pass
        env.close()
        return pd.DataFrame(rows), metrics
    finally:
        env.terminate_on_reference_lap = original_termination


def save_outputs(out_dir, trace, metrics, title, compare=None):
    """trace.csv, metrics.json and a lateral-error/speed vs progress plot (optionally vs a baseline)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    trace.to_csv(out_dir / "trace.csv", index=False)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({k: (v.item() if isinstance(v, np.generic) else v) for k, v in metrics.items()}, f, indent=2)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    series = [(title, trace)] + ([compare] if compare is not None else [])
    for name, tr in series:
        if "phase" in tr:
            tr = tr[tr.phase == "timed_lap"]
        if tr.empty:
            continue
        a1.plot(tr.progress_m, tr.lateral_error, label=name, lw=0.9)
        a2.plot(tr.progress_m, tr.speed_kmh, label=name, lw=0.9)
    for y in (-3, 3):
        a1.axhline(y, color="red", ls="--", lw=0.7)
    a1.axhline(0, color="0.5", lw=0.5)
    a1.set_ylabel("lateral error [m]")
    a2.set_ylabel("speed [km/h]")
    a2.set_xlabel("progress along reference line [m]")
    a1.legend()
    a1.set_title(title)
    fig.tight_layout()
    fig.savefig(out_dir / "lateral_speed_vs_progress.png", dpi=120)
    plt.close(fig)
