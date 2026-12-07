"""Config = upstream defaults <- shared RL defaults <- track config <- CLI overrides."""
from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from .paths import CONFIGS, REPO, UPSTREAM_CONFIG_YML


def load_config(path=None, overrides=()):
    base = OmegaConf.load(UPSTREAM_CONFIG_YML)
    defaults = OmegaConf.load(CONFIGS / "indy.yml")
    ours = OmegaConf.load(repo_path(path) if path else CONFIGS / "monza.yml")
    cfg = OmegaConf.merge(base, defaults, ours, OmegaConf.from_dotlist(list(overrides)))
    if Path(cfg.centerline.file).stem != f"{cfg.AssettoCorsa.track}-centerline":
        raise ValueError("centerline.file must match AssettoCorsa.track; select the track's config file.")
    reference_config(cfg)  # validate the selected target independently of the retained centerline
    return cfg


def reference_config(cfg):
    """Old saved configs keep their centerline target; new configs select either line."""
    selected = cfg.get("reference_line", {})
    kind = selected.get("kind", "centerline")
    if kind not in ("centerline", "racing_line"):
        raise ValueError("reference_line.kind must be centerline or racing_line")
    path = selected.get("file") or (cfg.centerline.file if kind == "centerline" else
                                   f"data/{cfg.AssettoCorsa.track}-racing_line.csv")
    suffix = "centerline" if kind == "centerline" else "racing_line"
    if Path(path).stem != f"{cfg.AssettoCorsa.track}-{suffix}":
        raise ValueError("reference_line.file must match the selected track and line kind")
    return {"kind": kind, "file": str(path)}


def baseline_config(cfg):
    """Copy of cfg with the baseline's env overrides applied (absolute actions)."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    cfg.AssettoCorsa.use_relative_actions = bool(cfg.baseline.use_relative_actions)
    cfg.steering.enabled = False  # the classical controller already produces smooth absolute commands
    return cfg


def script_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="task config (default: configs/monza.yml)")
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_args()
    return load_config(args.config, args.overrides)


def repo_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p
