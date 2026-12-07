"""Find completed, compatible checkpoints without loading replay or acquiring controls."""
from __future__ import annotations

import json
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from .config import load_config, reference_config


def training_signature(cfg):
    keys = ("track", "car", "ego_sampling_freq", "use_relative_actions", "add_previous_obs_to_state",
            "enable_task_id_in_obs", "max_steer_rate", "enable_sensors", "use_obs_extra", "use_target_speed")
    return {"reference_line": reference_config(cfg),
            "steering": OmegaConf.to_container(cfg.steering),
            "SAC": OmegaConf.to_container(cfg.SAC), "reward": OmegaConf.to_container(cfg.reward),
            "AssettoCorsa": {key: cfg.AssettoCorsa.get(key) for key in keys}}


def latest_checkpoint(runs: Path, cfg):
    # Prefer replay-bearing saves in the newest compatible run so a newer
    # best-reward weights snapshot does not discard accumulated experience.
    for run in sorted(runs.glob("*_sac"), reverse=True):
        candidates = []
        try:
            previous = load_config(run / "config.yml")
            if training_signature(previous) != training_signature(cfg):
                continue
            for metadata in (run / "model").glob("**/training_state.json"):
                folder = metadata.parent
                if (folder / "INCOMPLETE").exists():
                    continue
                if not all((folder / name).is_file() for name in
                           ("policy_net.pth", "online_q_net.pth", "target_q_net.pth")):
                    continue
                try:
                    state = json.loads(metadata.read_text())
                    if (state["track"], state["car"]) == (cfg.AssettoCorsa.track, cfg.AssettoCorsa.car):
                        candidates.append(((folder / "replay_buffer.pkl").is_file(),
                                           metadata.stat().st_mtime_ns, state["steps"], folder))
                except (OSError, ValueError, KeyError):
                    continue
        except (OSError, ValueError, KeyError, OmegaConfBaseException):
            continue
        if candidates:
            return max(candidates, key=lambda item: item[:3])[3]
    return None
