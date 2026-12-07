"""Read-only checks from test_gym, before acquiring vJoy or resetting the car."""
from __future__ import annotations

from .paths import add_upstream_to_path


def check_session(cfg):
    add_upstream_to_path()
    from AssettoCorsaEnv.ac_client import SimulationManagement
    from AssettoCorsaEnv.assettoCorsa import ModuleConfig

    management = SimulationManagement(ModuleConfig(cfg.AssettoCorsa).get_config())
    try:
        static = management.get_static_info()
        plugin = management.get_config()
    except OSError as exc:
        raise ConnectionError(
            "Cannot reach the AC plugin. Start the driving session with sensors_par enabled "
            f"on {cfg.AssettoCorsa.remote_machine_ip}:{cfg.AssettoCorsa.simulation_management_server_port}."
        ) from exc
    expected = (cfg.AssettoCorsa.track, cfg.AssettoCorsa.car)
    actual = (static.get("TrackFullName"), static.get("CarName"))
    if expected != actual:
        raise ValueError(f"Config expects {expected}, but the game is running {actual}.")
    for key in ("ego_sampling_freq", "vjoy_executed_by_server"):
        if plugin.get(key) != cfg.AssettoCorsa[key]:
            raise ValueError(f"Plugin {key}={plugin.get(key)}, config {key}={cfg.AssettoCorsa[key]}.")
    if not static.get("autoShifterOn"):
        raise ValueError("Enable automatic gears in the game; this policy controls steering, throttle and brake.")
    print(f"Game: {actual[0]} / {actual[1]}; automatic gears ON; {plugin['ego_sampling_freq']} Hz")
    return static, plugin
