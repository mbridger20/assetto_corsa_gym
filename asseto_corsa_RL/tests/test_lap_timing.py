"""Start/finish timing regressions independent of AC, vJoy or wall-clock sleeps."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from acrl_indy.lap_timing import FlyingLapTimer
from acrl_indy.rollout import run_lap


def sample(position, timestamp, last_time=0, invalidated=False, lateral=.2):
    return {"NormalizedSplinePosition": position, "timestamp_ac": timestamp,
            "speed": 10., "iLastTime": last_time, "LapInvalidated": invalidated,
            "LapCount": 0, "completedLaps": 0, "lateral": lateral,
            "world_position_x": position * 1000, "world_position_y": lateral,
            "steer_rate_deg_s": 0., "out_of_track": 0}


def circuit(last_time=0):
    # Actual crossings are at t=20 and t=120, not t=0 (the initial reset).
    return [sample(.8, 0, lateral=2.5), sample(.9, 10, lateral=2.5),
            sample(.99, 19, lateral=2.5), sample(.01, 21), sample(.5, 70),
            sample(.99, 119), sample(.01, 121, last_time)]


def test_first_crossing_starts_second_finishes_even_with_zero_lap_counters():
    states = circuit()
    timer = FlyingLapTimer(states[0], 1000)
    events = [timer.update(s) for s in states[1:]]
    assert events == [None, None, "start", None, None, "finish"]
    assert timer.start_timestamp == pytest.approx(20)
    assert timer.lap_time_s == pytest.approx(100)
    assert timer.timing_source == "interpolated_timestamp_ac"
    assert timer.progress_fraction == 1


def test_fresh_native_last_lap_time_is_preferred_but_stale_time_is_not():
    states = circuit(last_time=99750)
    timer = FlyingLapTimer(states[0], 1000)
    for state in states[1:]:
        timer.update(state)
    assert timer.lap_time_s == 99.75 and timer.elapsed_s == 99.75
    assert timer.timing_source == "ac_iLastTime"
    for state in states:
        state["iLastTime"] = 99750
    timer = FlyingLapTimer(states[0], 1000)
    for state in states[1:]:
        timer.update(state)
    assert timer.lap_time_s == pytest.approx(100)
    assert timer.timing_source == "interpolated_timestamp_ac"


def test_reverse_crossing_and_line_jitter_do_not_complete_a_lap():
    timer = FlyingLapTimer(sample(.01, 0), 1000)
    assert timer.update(sample(.99, 1)) is None and not timer.started
    assert timer.update(sample(.001, 2)) == "start"
    for i in range(3, 20):
        timer.update(sample(.999 if i % 2 else .001, i))
    assert not timer.finished and timer.lap_time_s is None


def test_delayed_out_lap_time_is_not_mistaken_for_the_flying_lap():
    states = circuit()
    for state in states[4:]:
        state["iLastTime"] = 199000  # out-lap result arrived after the initial crossing
    timer = FlyingLapTimer(states[0], 1000)
    for state in states[1:]:
        timer.update(state)
    assert timer.lap_time_s == pytest.approx(100)
    assert timer.timing_source == "interpolated_timestamp_ac"


@pytest.mark.parametrize("bad", [sample(.02, .04), sample(.96, -1)])
def test_teleport_or_clock_reset_never_produces_a_lap_time(bad):
    timer = FlyingLapTimer(sample(.95, 0), 1000)
    timer.update(bad)
    assert timer.invalid_reason in ("position_discontinuity", "telemetry_clock_reset")
    assert timer.lap_time_s is None


def test_invalidated_flag_from_out_lap_is_excluded():
    states = circuit()
    states[1]["LapInvalidated"] = True
    states[2]["LapInvalidated"] = True
    timer = FlyingLapTimer(states[0], 1000)
    for state in states[1:]:
        timer.update(state)
    assert timer.finished and not timer.lap_invalidated
    states[4]["LapInvalidated"] = True
    timer = FlyingLapTimer(states[0], 1000)
    for state in states[1:]:
        timer.update(state)
    assert timer.finished and timer.lap_invalidated


class ScriptedEnv:
    def __init__(self, states, fail_at=None):
        self.samples, self.fail_at = states, fail_at
        self.ctrl_rate = 1
        self.cl = SimpleNamespace(length=1000.)
        self.track_length = 1000
        self.current_actions = np.array([0., -1., -1.])
        self.terminate_on_reference_lap = True
        self.reference_kind = "racing_line"
        self.closed = self.recovered = False

    def reset(self):
        self.index = 0
        self.state = self.samples[0]
        return np.zeros(1)

    def set_actions(self, action):
        pass

    def step(self, action):
        assert not self.terminate_on_reference_lap  # full-lap distance cannot stop the out lap
        self.index += 1
        self.state = self.samples[self.index]
        failed = self.index == self.fail_at
        info = {"progress_m": self.index * 200., "reference_s": self.state["NormalizedSplinePosition"] * 1000,
                "lateral_error": self.state["lateral"], "lap_completed": self.index >= 5}
        if failed:
            info["termination_reason"] = "lateral_error"
        return np.zeros(1), 1., failed, info

    def recover_car(self):
        self.recovered = True

    def close(self):
        self.closed = True


def policy(obs, state):
    return np.zeros(3), None


def test_rollout_excludes_approach_from_time_accuracy_and_plots():
    env = ScriptedEnv(circuit())
    trace, metrics = run_lap(env, policy, 20, timing_mode="flying", log_every=0)
    assert metrics["lap_completed"] == 1 and metrics["success"] == 1
    assert metrics["lap_time_s"] == pytest.approx(100)
    assert metrics["lat_rms"] == pytest.approx(.2)  # out-lap 2.5 m deviation is not scored
    assert metrics["progress_m"] == pytest.approx(1000)
    assert list(trace.phase) == ["out_lap", "out_lap", "timed_lap", "timed_lap", "timed_lap", "timed_lap"]
    assert trace.iloc[-1].t == pytest.approx(100)
    assert env.closed and env.recovered and env.terminate_on_reference_lap


@pytest.mark.parametrize("fail_at,started", [(2, False), (4, True)])
def test_failure_before_or_after_start_never_reports_completed_time(fail_at, started):
    env = ScriptedEnv(circuit(), fail_at=fail_at)
    _, metrics = run_lap(env, policy, 20, timing_mode="flying", log_every=0)
    assert metrics["lap_started"] is started and not metrics["lap_completed"]
    assert metrics["lap_time_s"] is None and metrics["success"] == 0
    assert env.terminate_on_reference_lap


def test_timeout_before_second_crossing_has_no_completed_lap_time():
    env = ScriptedEnv(circuit())
    _, metrics = run_lap(env, policy, 5, timing_mode="flying", log_every=0)
    assert metrics["lap_started"] and not metrics["lap_completed"]
    assert metrics["lap_time_s"] is None and metrics["termination_reason"] == "time_limit"


def test_rollout_restores_reference_termination_on_exception():
    env = ScriptedEnv(circuit())
    def bad_policy(obs, state):
        raise RuntimeError("test failure")
    with pytest.raises(RuntimeError, match="test failure"):
        run_lap(env, bad_policy, 20, timing_mode="flying")
    assert env.terminate_on_reference_lap
