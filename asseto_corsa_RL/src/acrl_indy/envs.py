"""Build upstream's AssettoCorsaEnv with the selected reference line and control wrapper."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .centerline import Centerline
from .config import repo_path, reference_config
from .paths import AC_CONFIGS_OVERLAY, add_upstream_to_path
from .reward import CenterlineRewardWrapper


def _check_overlay(cfg):
    track_cfg = AC_CONFIGS_OVERLAY / "tracks" / "config.yaml"
    car_dir = AC_CONFIGS_OVERLAY / "cars" / cfg.AssettoCorsa.car
    if not track_cfg.exists() or not car_dir.exists():
        raise FileNotFoundError(
            f"{AC_CONFIGS_OVERLAY} is missing or incomplete. Run: python scripts/prepare_assets.py")
    from omegaconf import OmegaConf
    tracks = OmegaConf.load(track_cfg)
    if cfg.AssettoCorsa.track not in tracks:
        raise ValueError("The prepared assets belong to a different track. Rerun scripts/prepare_assets.py --config <config>.")
    entry = tracks[cfg.AssettoCorsa.track]
    for key in ("track_file", "track_grid_file", "ref_lap_file"):
        path = track_cfg.parent / entry[key]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run scripts/prepare_assets.py.")


def make_upstream_env(cfg, work_dir):
    add_upstream_to_path()
    import AssettoCorsaEnv.assettoCorsa as assettoCorsa

    _check_overlay(cfg)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    selected_path = repo_path(reference_config(cfg)["file"])
    if not selected_path.is_file():
        raise FileNotFoundError(f"Missing reference line {selected_path}; run scripts/prepare_assets.py")
    # Override per instance: evaluating an older checkpoint must not rewrite the
    # shared overlay or accidentally use a newer run's racing line observations.
    class ReferenceEnv(assettoCorsa.ac_env.AssettoCorsaEnv):
        def set_track(self, track):
            super().set_track(track)
            self.ref_lap_file = str(selected_path)

    module = assettoCorsa.ModuleConfig(cfg.AssettoCorsa)
    return ReferenceEnv(module.get_config(), output_path=str(work_dir) + os.sep,
                        ac_configs_path=str(AC_CONFIGS_OVERLAY), max_episode_steps=module.max_episode_steps)


def make_env(cfg, work_dir, summary_writer=None):
    env = make_upstream_env(cfg, work_dir)
    try:
        reference = reference_config(cfg)
        cl = Centerline.from_csv(repo_path(reference["file"]))
        return CenterlineRewardWrapper(env, cl, cfg.reward, summary_writer=summary_writer,
                                       steering_cfg=cfg.steering, reference_kind=reference["kind"])
    except Exception:
        env.client.close()
        raise


def max_steer_deg(cfg):
    """Steering-wheel degrees at steer = +1, from the car's steer_map.csv (same read as upstream)."""
    df = pd.read_csv(AC_CONFIGS_OVERLAY / "cars" / cfg.AssettoCorsa.car / "steer_map.csv")
    return float(df.values[1, 1] / df.values[1, 0])
