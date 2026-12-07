"""Offline tests: real upstream env + our wrapper/baseline/scripts/SAC, against tests/fake_client.py.

Needs the `acrl` env (Python 3.9 + upstream requirements) and `python scripts/prepare_assets.py`
(the overlay and occupancy grid). Run: python -m pytest tests -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from acrl_indy.centerline import Centerline  # noqa: E402
from acrl_indy.config import baseline_config, load_config, repo_path, reference_config  # noqa: E402
from acrl_indy.paths import AC_CONFIGS_OVERLAY, add_upstream_to_path  # noqa: E402
from tests import fake_client  # noqa: E402

pytestmark = pytest.mark.skipif(not (AC_CONFIGS_OVERLAY / "tracks" / "config.yaml").exists(),
                                reason="run scripts/prepare_assets.py first")


@pytest.fixture
def cl():
    return Centerline.from_csv(repo_path(reference_config(load_config())["file"]))


@pytest.fixture(autouse=True)
def fake_ac(cl, monkeypatch):
    fake_client.install_import_stubs()
    add_upstream_to_path()
    import AssettoCorsaEnv.ac_env as ac_env
    import AssettoCorsaEnv.ac_client as ac_client
    from acrl_indy.envs import max_steer_deg

    cfg = load_config()
    fake_client.SIM = fake_client.Sim(cl, max_steer_deg=max_steer_deg(cfg),
                                     steer_ratio=cfg.baseline.steer_ratio,
                                     wheelbase=cfg.baseline.wheelbase_m)
    monkeypatch.setattr(ac_env, "Client", fake_client.FakeClient)
    monkeypatch.setattr(ac_client, "SimulationManagement", fake_client._SimManagement)
    return fake_client.SIM


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_script(name, monkeypatch, tmp_path, argv=()):
    mod = _load_script(name)
    monkeypatch.setattr(mod, "RUNS", tmp_path, raising=False)
    monkeypatch.setattr(sys, "argv", [name, *argv])
    with pytest.raises(SystemExit) as e:
        mod.main()
    return e.value.code


def test_centerline_projection(cl):
    s, lat, i = cl.project(cl.point_at(1234.5))
    assert s == pytest.approx(1234.5, abs=0.05) and abs(lat) < 0.05
    # 2 m to the left of the line (CCW of heading) gives lateral +2.
    h = cl.heading_at(500.0)
    p = cl.point_at(500.0) + 2.0 * np.array([-np.sin(h), np.cos(h)])
    assert cl.project(p)[1] == pytest.approx(2.0, abs=0.05)
    assert Centerline.progress_delta(1.0, cl.length - 1.0, cl.length) == pytest.approx(2.0)


def test_upstream_env_uses_selected_racing_line(tmp_path):
    from acrl_indy.envs import make_env

    env = make_env(load_config(), tmp_path)
    assert Path(env.ref_lap_file).name == Path(reference_config(load_config())["file"]).name
    obs = env.reset()
    assert obs.shape == env.observation_space.shape
    # upstream's own gap is now measured to the centerline; it should match our lateral error.
    env.set_actions(np.array([0.0, 0.5, -1.0]))
    _, _, _, info = env.step(None)
    assert abs(abs(env.state["gap"]) - abs(info["lateral_error"])) < 0.2


def test_filtered_direct_step_reward_and_racing_line_logging(tmp_path):
    from acrl_indy.envs import make_env
    cfg = load_config()
    scalars = []
    writer = type("Writer", (), {"add_scalar": lambda self, tag, value, step: scalars.append(tag),
                                 "flush": lambda self: None})()
    env = make_env(cfg, tmp_path, summary_writer=writer)
    try:
        env.reset()
        raw = np.array([1., .5, -1.])
        _, reward, _, _ = env.step(raw)  # this route must filter, just like SAC set_actions()/step(None)
        assert env.raw_actions[0] < raw[0]
        assert np.array_equal(raw, np.array([1., .5, -1.]))
        st = env.state
        assert reward == pytest.approx(sum(st[k] for k in
            ("r_progress", "r_lat", "r_dsteer", "r_steer_rate", "r_steer_jerk")))
        assert st["r_steer_rate"] < 0 and st["r_steer_jerk"] < 0
        env.close()
        assert "racing_line/lat_rms" in scalars and "centerline/lat_rms" not in scalars
        assert "steering/steer_rate_rms_deg_s" in scalars
        env.reset()
        assert env.steering_filter.previous_delta == 0 and env._previous_rate == 0
    finally:
        env.close()


def test_smoke_gym_detects_steer_sign(monkeypatch, tmp_path, capsys):
    assert _run_script("smoke_gym", monkeypatch, tmp_path) == 0
    out = capsys.readouterr().out
    assert f"set baseline.steer_sign: {fake_client.STEER_SIGN_TRUE}" in out


def test_smoke_reset(monkeypatch, tmp_path, fake_ac):
    assert _run_script("smoke_reset", monkeypatch, tmp_path) == 0
    assert fake_ac.resets >= 2


def test_baseline_completes_lap_with_correct_sign(monkeypatch, tmp_path, capsys):
    code = _run_script("run_baseline", monkeypatch, tmp_path, [f"baseline.steer_sign={fake_client.STEER_SIGN_TRUE}"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "OVERALL       : PASS" in out
    assert list(tmp_path.glob("baseline_*/lateral_speed_vs_progress.png"))


def test_baseline_wrong_sign_fails(monkeypatch, tmp_path, capsys):
    code = _run_script("run_baseline", monkeypatch, tmp_path, [f"baseline.steer_sign={-fake_client.STEER_SIGN_TRUE}"])
    assert code == 1


def test_flying_lap_with_real_wrapper_and_fake_car(tmp_path):
    from acrl_indy.envs import make_env, max_steer_deg
    from acrl_indy.pure_pursuit import PurePursuitController
    from acrl_indy.rollout import run_lap
    cfg = baseline_config(load_config())
    env = make_env(cfg, tmp_path)
    ctrl = PurePursuitController(env.cl, cfg.baseline, max_steer_deg(cfg))
    try:
        trace, metrics = run_lap(env, lambda obs, state: ctrl.act(state, 1 / env.ctrl_rate),
                                 cfg.eval.max_time_s, log_every=0, timing_mode="flying")
        assert metrics["lap_started"] and metrics["lap_completed"] and metrics["success"]
        assert metrics["lap_time_s"] > 100
        assert metrics["timing_source"] == "interpolated_timestamp_ac"
        assert (trace.phase == "out_lap").any() and (trace.phase == "timed_lap").any()
        assert trace[trace.phase == "out_lap"].t.isna().all()
        assert metrics["progress_m"] == pytest.approx(env.cl.length)
        assert env.terminate_on_reference_lap  # training's normal end condition is restored
    finally:
        env.close()


@pytest.mark.parametrize("track_limits_only", [False, True])
def test_eval_defaults_to_flying_and_keeps_historical_results(monkeypatch, tmp_path, capsys, track_limits_only):
    import json
    import pandas as pd
    from acrl_indy.metrics import EpisodeTracker
    from discor.algorithm import eval as eval_module
    mod = _load_script("eval")
    model = tmp_path / "model"
    old = model / "eval"
    old.mkdir(parents=True)
    historical = old / "metrics.json"
    historical.write_text('{"historical": true}')
    class Algorithm:
        def __init__(self, **kwargs):
            pass
        def load_models(self, path):
            pass
    monkeypatch.setattr(eval_module, "EvalAlgorithm", Algorithm)
    def rollout(env, policy, max_time_s, timing_mode):
        assert timing_mode == "flying"
        assert env.enable_out_of_track_termination and env.use_ac_out_of_track
        assert (env.lat_limit == float("inf")) is track_limits_only
        metrics = EpisodeTracker(1000).metrics()
        metrics.update(lap_completed=1, lap_time_s=123.456, lap_valid=True, timing_source="ac_iLastTime",
                       success=1, termination_reason="flying_lap_completed", wall_time_s=150)
        if track_limits_only:
            # A valid on-track lap can miss the tighter line-tracking target.
            metrics.update(success=0, lat_rms=1.2, lat_max=4.1, lap_lat_rms=1.2, lap_lat_max=4.1)
        return pd.DataFrame([{"progress_m": 1000., "lateral_error": .1, "speed_kmh": 100.,
                              "phase": "timed_lap"}]), metrics
    monkeypatch.setattr(mod, "run_lap", rollout)
    flags = ["--track-limits-only"] if track_limits_only else []
    monkeypatch.setattr(sys, "argv", ["eval", str(model), "--timing", "flying", *flags, "device=cpu"])
    with pytest.raises(SystemExit) as result:
        mod.main()
    assert result.value.code == 0
    assert json.loads(historical.read_text()) == {"historical": True}
    folder = "eval_flying_track_limits" if track_limits_only else "eval_flying"
    saved = json.loads((model / folder / "metrics.json").read_text())
    assert saved["timing_success"] == 1
    assert saved["tracking_success"] == (0 if track_limits_only else 1)
    output = capsys.readouterr().out
    assert "Flying lap: 2:03.456" in output
    if track_limits_only:
        assert "tracking criteria: FAIL" in output


@pytest.mark.parametrize("lap_valid,oot_events", [(False, 0), (True, 1)])
def test_eval_track_limits_profile_still_rejects_an_invalid_lap(monkeypatch, tmp_path, lap_valid, oot_events):
    import pandas as pd
    from acrl_indy.metrics import EpisodeTracker
    from discor.algorithm import eval as eval_module
    mod = _load_script("eval")
    class Algorithm:
        def __init__(self, **kwargs):
            pass
        def load_models(self, path):
            pass
    monkeypatch.setattr(eval_module, "EvalAlgorithm", Algorithm)
    def rollout(env, policy, max_time_s, timing_mode):
        metrics = EpisodeTracker(1000).metrics()
        metrics.update(lap_completed=1, lap_time_s=123.456, lap_valid=lap_valid, timing_source="ac_iLastTime",
                       oot_events=oot_events, success=0, termination_reason="flying_lap_completed", wall_time_s=150)
        return pd.DataFrame([{"progress_m": 1000., "lateral_error": .1, "speed_kmh": 100.,
                              "phase": "timed_lap"}]), metrics
    monkeypatch.setattr(mod, "run_lap", rollout)
    monkeypatch.setattr(sys, "argv", ["eval", str(tmp_path / "model"), "--track-limits-only", "device=cpu"])
    with pytest.raises(SystemExit) as result:
        mod.main()
    assert result.value.code == 1


def test_disabling_line_cutoff_still_stops_real_environment_off_track(tmp_path, fake_ac, cl):
    from acrl_indy.envs import make_env
    env = make_env(load_config(), tmp_path)
    try:
        env.lat_limit = float("inf")
        env.reset()
        s = cl.length - 40
        point = cl.point_at(s)
        h = cl.heading_at(s)
        fake_ac.x, fake_ac.y = point + 10 * np.array([-np.sin(h), np.cos(h)])
        fake_ac.v = 5
        env.set_actions(np.array([0., 0., -1.]))
        _, _, done, info = env.step(None)
        assert done and env.state["out_of_track"]
        assert info["termination_reason"] == "out_of_track"
    finally:
        env.close()


def test_reward_and_lateral_termination(tmp_path):
    from acrl_indy.envs import make_env

    cfg = baseline_config(load_config())
    env = make_env(cfg, tmp_path)
    env.reset()
    rewards, info, done = [], {}, False
    for _ in range(25 * 20):
        env.set_actions(np.array([0.05, 0.0, -1.0]))  # constant small steer: drifts off the centerline
        _, r, done, info = env.step(None)
        rewards.append(r)
        if done:
            break
    assert done and info["termination_reason"] in ("lateral_error", "out_of_track")
    assert info["termination_reason"] == "lateral_error"  # 4 m limit is inside the ~6.5 m half-width
    assert env.state["reward"] == pytest.approx(rewards[-1])
    stats = env.close()
    assert "lat_rms" in stats and "progress_m" in stats and stats["ep_reward"] == pytest.approx(sum(rewards[-len(env.states):]), rel=1e-6)


def test_upstream_sac_agent_runs(tmp_path):
    import torch
    torch.set_num_threads(1)

    from acrl_indy.envs import make_env
    from discor.agent import Agent
    from discor.algorithm import SAC
    from omegaconf import OmegaConf

    cfg = load_config(None, ["AssettoCorsa.max_episode_py_time=6", "Agent.start_steps=60",
                             "Agent.batch_size=32", "Agent.memory_size=2000", "Agent.checkpoint_freq=0"])
    env = make_env(cfg, tmp_path)
    algo = SAC(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0],
               device=torch.device("cpu"), seed=0, **OmegaConf.to_container(cfg.SAC))
    agent = Agent(env=env, test_env=env, algo=algo, log_dir=str(tmp_path) + "/", device=torch.device("cpu"),
                  seed=0, **cfg.Agent, wandb_logger=None)
    for _ in range(2):
        agent.train_episode()
    assert agent._steps > 60
    summary = (tmp_path / "summary.csv").read_text()
    assert "lat_rms" in summary and "progress_m" in summary
    agent.save(str(tmp_path / "model" / "final"), save_buffer=True)
    assert (tmp_path / "model" / "final" / "policy_net.pth").exists()


def test_completed_lap_terminates_and_logs(tmp_path, fake_ac, cl):
    from acrl_indy.envs import make_env
    env = make_env(baseline_config(load_config()), tmp_path)
    try:
        env.reset()
        env.tracker.progress_m = cl.length - 0.01
        fake_ac.v = 5.0
        env.set_actions(np.array([0.0, -1.0, -1.0]))
        _, _, done, info = env.step(None)
        assert done and info["terminated"] and info["termination_reason"] == "lap_completed"
        stats = env.close()
        assert stats["lap_completed"] == 1
        assert list(tmp_path.glob("laps/*_states.parquet"))
        assert env.close() is stats  # repeated cleanup must not create another episode
    finally:
        env.close()


def test_training_entry_step_budget_and_resume(monkeypatch, tmp_path):
    import json
    import torch
    from acrl_indy import train
    torch.set_num_threads(1)
    monkeypatch.setattr(train, "RUNS", tmp_path)
    overrides = ["device=cpu", "Agent.start_steps=20", "Agent.batch_size=8",
                 "Agent.memory_size=200", "Agent.checkpoint_freq=20",
                 "SAC.policy_hidden_units=[32,32]", "SAC.q_hidden_units=[32,32]",
                 "AssettoCorsa.max_episode_py_time=2"]
    monkeypatch.setattr(sys, "argv", ["train", "Agent.num_steps=93", *overrides])
    train.main()
    run = next(tmp_path.glob("*_sac"))
    final = run / "model" / "final"
    state = json.loads((final / "training_state.json").read_text())
    assert state["steps"] == 93 and state["episodes"] == 2
    assert (final / "replay_buffer.pkl").exists()
    assert list((run / "model" / "checkpoints").glob("step_*/policy_net.pth"))
    monkeypatch.setattr(sys, "argv", ["train", "--load_path", str(final), "Agent.num_steps=115", *overrides])
    train.main()
    resumed = next(p for p in tmp_path.glob("*_sac") if p != run)
    state = json.loads((resumed / "model" / "final" / "training_state.json").read_text())
    assert state["steps"] == 115 and state["episodes"] == 3
    checkpoint = run / "model" / "checkpoints" / "step_00000080"
    monkeypatch.setattr(sys, "argv", ["train", "--load_path", str(checkpoint), "Agent.num_steps=115", *overrides])
    train.main()
    checkpoint_run = next(p for p in tmp_path.glob("*_sac") if p not in (run, resumed))
    state = json.loads((checkpoint_run / "model" / "final" / "training_state.json").read_text())
    assert state["steps"] == 115 and state["start_steps"] == 100


def test_continuous_training_rotates_resumes_and_stops(monkeypatch, tmp_path):
    import json
    import torch
    from acrl_indy import train
    from acrl_indy.checkpoints import latest_checkpoint
    torch.set_num_threads(1)
    monkeypatch.setattr(train, "RUNS", tmp_path)
    real_make_env = train.make_env
    transitions = [0]
    stop_after = [135]
    stop_file = tmp_path / "STOP_TRAINING"

    def stopping_env(*args, **kwargs):
        env = real_make_env(*args, **kwargs)
        real_step = env.step

        def step(action=None):
            result = real_step(action)
            transitions[0] += 1
            if transitions[0] >= stop_after[0]:
                stop_file.touch()
            return result

        env.step = step
        return env

    monkeypatch.setattr(train, "make_env", stopping_env)
    overrides = ["device=cpu", "Agent.num_steps=7", "Agent.start_steps=20", "Agent.batch_size=8",
                 "Agent.memory_size=200", "train.recovery_interval_steps=30",
                 "train.stall_check_steps=30", "train.stall_min_progress_m=100000",
                 "SAC.policy_hidden_units=[32,32]", "SAC.q_hidden_units=[32,32]",
                 "AssettoCorsa.max_episode_py_time=2"]
    monkeypatch.setattr(sys, "argv", ["train", "--continuous", "--resume-latest", *overrides])
    train.main()
    run = next(tmp_path.glob("*_sac"))
    final = run / "model" / "final"
    state = json.loads((final / "training_state.json").read_text())
    assert state["steps"] == 135  # exceeded the cap and the stall check; stopped mid-episode
    assert (run / "model" / "recovery_0" / "replay_buffer.pkl").exists()
    assert (run / "model" / "recovery_1" / "replay_buffer.pkl").exists()
    assert not (run / "model" / "checkpoints").exists()
    cfg = load_config(None, overrides)
    assert latest_checkpoint(tmp_path, cfg) == final
    # A partial write is never selected, even when its old metadata exists.
    (final / "INCOMPLETE").touch()
    assert latest_checkpoint(tmp_path, cfg).name == "recovery_1"
    (final / "INCOMPLETE").unlink()
    assert latest_checkpoint(tmp_path, load_config()) is None  # incompatible network architecture
    saved_optimizer = torch.load(final / "optimizer_state.pt", map_location="cpu")
    assert saved_optimizer["learning_steps"] == 115
    assert saved_optimizer["alpha_optim"]["state"]

    with pytest.raises(ValueError, match="Stop file already exists"):
        train.main()
    stop_file.unlink()
    transitions[0] = 0
    stop_after[0] = 25
    train.main()
    resumed = next(p for p in tmp_path.glob("*_sac") if p != run)
    resumed_final = resumed / "model" / "final"
    state = json.loads((resumed_final / "training_state.json").read_text())
    assert state["steps"] == 160 and state["start_steps"] == 20
    optimizer = torch.load(resumed_final / "optimizer_state.pt", map_location="cpu")
    assert optimizer["learning_steps"] == 140  # optimizer/entropy tuning continued across launches
    import pickle
    with (resumed_final / "replay_buffer.pkl").open("rb") as handle:
        replay = pickle.load(handle)
    assert len(replay) >= 154  # retained old experience, apart from pending n-step returns


def test_failed_resume_does_not_save_a_fresh_policy(monkeypatch, tmp_path):
    from acrl_indy import train
    from acrl_indy.agent import TrainingAgent
    monkeypatch.setattr(train, "RUNS", tmp_path)

    def broken_load(*args, **kwargs):
        raise ValueError("Checkpoint is incompatible")

    monkeypatch.setattr(TrainingAgent, "load", broken_load)
    monkeypatch.setattr(sys, "argv", ["train", "--load_path", str(tmp_path / "broken"), "device=cpu"])
    with pytest.raises(ValueError, match="Checkpoint is incompatible"):
        train.main()
    assert not list(tmp_path.glob("*_sac/model/**/training_state.json"))


def test_warm_start_transfers_only_actor_and_collects_new_replay(tmp_path):
    import json
    import torch
    from omegaconf import OmegaConf
    from acrl_indy.agent import TrainingAgent
    from acrl_indy.envs import make_env
    from discor.algorithm import SAC
    torch.set_num_threads(1)
    cfg = load_config(None, ["Agent.start_steps=30", "Agent.batch_size=8", "Agent.memory_size=100",
                             "Agent.checkpoint_freq=0", "SAC.policy_hidden_units=[32,32]",
                             "SAC.q_hidden_units=[32,32]", "AssettoCorsa.max_episode_py_time=0.4"])
    source_dir = tmp_path / "source"
    source_env = make_env(cfg, source_dir)
    source_algo = SAC(state_dim=source_env.observation_space.shape[0], action_dim=3,
                      device=torch.device("cpu"), seed=0, **OmegaConf.to_container(cfg.SAC))
    source = TrainingAgent(env=source_env, test_env=source_env, algo=source_algo,
                           log_dir=str(source_dir), device=torch.device("cpu"), **cfg.Agent)
    source.train_episode()
    checkpoint = source_dir / "model" / "final"
    source.save(checkpoint)
    target_env = make_env(cfg, tmp_path / "target")
    target_algo = SAC(state_dim=target_env.observation_space.shape[0], action_dim=3,
                      device=torch.device("cpu"), seed=123, **OmegaConf.to_container(cfg.SAC))
    target = TrainingAgent(env=target_env, test_env=target_env, algo=target_algo,
                           log_dir=str(tmp_path / "target"), device=torch.device("cpu"), **cfg.Agent)
    critics_before = {k: v.clone() for k, v in target_algo._online_q_net.state_dict().items()}
    try:
        target.warm_start_policy(checkpoint)
        assert target._steps == 0 and len(target._replay_buffer) == 0 and target._start_steps == 0
        assert target._warm_start_min_replay == 30
        for key, value in source_algo._policy_net.state_dict().items():
            assert torch.equal(value, target_algo._policy_net.state_dict()[key])
        for key, value in critics_before.items():
            assert torch.equal(value, target_algo._online_q_net.state_dict()[key])
        for _ in range(3):
            target.train_episode()
        assert target_algo._learning_steps == 0  # transferred policy acts while replay fills
        target.train_episode()
        assert target_algo._learning_steps > 0
        target.save(tmp_path / "warm_checkpoint")
        state = json.loads((tmp_path / "warm_checkpoint" / "training_state.json").read_text())
        assert state["warm_start_min_replay"] == 30 and state["reference_kind"] == "racing_line"
    finally:
        source_env.close()
        target_env.close()
        source._writer.close()
        target._writer.close()


def test_legacy_config_keeps_centerline_and_resume_rejects_changed_task(monkeypatch, tmp_path):
    from omegaconf import OmegaConf
    from acrl_indy import train
    from acrl_indy.envs import make_env
    from acrl_indy.checkpoints import latest_checkpoint
    from acrl_indy.config import reference_config
    cfg = load_config()
    del cfg["reference_line"]
    del cfg["steering"]
    cfg.AssettoCorsa.max_steer_rate = 900
    cfg.reward.w_dsteer = 1
    del cfg.reward["w_steer_rate"]
    del cfg.reward["w_steer_jerk"]
    legacy_path = tmp_path / "legacy.yml"
    OmegaConf.save(cfg, legacy_path)
    legacy = load_config(legacy_path)
    assert reference_config(legacy)["kind"] == "centerline" and not legacy.steering.enabled
    env = make_env(legacy, tmp_path / "legacy_env")
    try:
        assert Path(env.ref_lap_file).name == "monza-centerline.csv"
    finally:
        env.close()
    # A genuinely saved legacy checkpoint is readable, but full replay resume is
    # rejected when the new default uses a different reference/reward/actuator.
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    common = ["device=cpu", "Agent.memory_size=100", "Agent.num_steps=12", "Agent.start_steps=30",
              "Agent.batch_size=8", "SAC.policy_hidden_units=[32,32]", "SAC.q_hidden_units=[32,32]"]
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(legacy_path), *common])
    train.main()
    final = next((tmp_path / "runs").glob("*_sac/model/final"))
    current = load_config(None, common)
    assert latest_checkpoint(tmp_path / "runs", current) is None
    monkeypatch.setattr(sys, "argv", ["train", "--load_path", str(final), *common])
    with pytest.raises(ValueError, match="warm-start"):
        train.main()
