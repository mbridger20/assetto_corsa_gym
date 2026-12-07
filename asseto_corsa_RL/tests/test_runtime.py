"""Regression checks for the Windows control failures seen in the notebooks."""
from types import SimpleNamespace
from unittest.mock import Mock
import os

import pytest

from acrl_indy.config import load_config
from acrl_indy.paths import add_upstream_to_path


def driver(monkeypatch, *, acquire=1, update=1):
    if os.name != "nt":
        pytest.skip("Windows vJoy DLL interface")
    add_upstream_to_path()
    from acrl_indy import compat
    from AssettoCorsaPlugin.plugins.sensors_par import car_control
    dll = SimpleNamespace(AcquireVJD=Mock(return_value=acquire),
                          RelinquishVJD=Mock(return_value=None),
                          UpdateVJD=Mock(return_value=update), GetOwnerPid=Mock(return_value=42))
    monkeypatch.setattr(compat.ctypes, "CDLL", lambda path: dll)
    return car_control.vJoy(), dll


def test_vjoy_busy_is_reported(monkeypatch):
    vjoy, dll = driver(monkeypatch, acquire=0)
    with pytest.raises(RuntimeError, match="owner PID 42"):
        vjoy.open()
    assert not vjoy.acquired


def test_vjoy_release_and_next_episode_reacquire(monkeypatch):
    vjoy, dll = driver(monkeypatch)
    vjoy.open()
    vjoy.close()
    vjoy.close()
    assert not vjoy.acquired
    dll.RelinquishVJD.assert_called_once_with(1)
    vjoy.update(vjoy.generateJoystickPosition(wAxisX=16384))
    assert vjoy.acquired and dll.AcquireVJD.call_count == 2
    vjoy.close()


def test_rejected_control_update_is_reported(monkeypatch):
    vjoy, dll = driver(monkeypatch, update=0)
    try:
        with pytest.raises(RuntimeError, match="update failed"):
            vjoy.update(vjoy.generateJoystickPosition())
    finally:
        vjoy.close()


def test_session_checks_fail_before_controller_acquisition(monkeypatch):
    add_upstream_to_path()
    from AssettoCorsaEnv import ac_client
    from acrl_indy.session import check_session
    management = Mock()
    management.get_static_info.return_value = {"TrackFullName": "imola", "CarName": "bmw_z4_gt3",
                                               "autoShifterOn": 1}
    management.get_config.return_value = {"ego_sampling_freq": 25, "vjoy_executed_by_server": False}
    monkeypatch.setattr(ac_client, "SimulationManagement", lambda cfg: management)
    with pytest.raises(ValueError, match="game is running"):
        check_session(load_config())
    management.get_static_info.return_value["TrackFullName"] = "monza"
    management.get_static_info.return_value["autoShifterOn"] = 0
    with pytest.raises(ValueError, match="automatic gears"):
        check_session(load_config())


def test_default_and_original_task_configs():
    cfg = load_config()
    assert (cfg.AssettoCorsa.track, cfg.AssettoCorsa.car) == ("monza", "bmw_z4_gt3")
    assert cfg.disable_wandb and cfg.AssettoCorsa.use_relative_actions
    cfg = load_config("configs/indy.yml")
    assert (cfg.AssettoCorsa.track, cfg.AssettoCorsa.car) == ("indianapolis_sp", "ks_mazda_miata")
