"""Upstream SAC loop with complete progress metadata for checkpoint/resume."""
from __future__ import annotations

import json
import math
from pathlib import Path

from discor.agent import Agent
from .config import load_config
from .checkpoints import training_signature


class TrainingAgent(Agent):
    def __init__(self, *args, task_config=None, **kwargs):
        self.task_config = task_config
        self._warm_start_min_replay = 0
        self._warm_start_source = None
        super().__init__(*args, **kwargs)

    def warm_start_policy(self, path):
        """Transfer only the actor to a changed reward/action mapping; collect new replay."""
        path = Path(path)
        if (path / "INCOMPLETE").exists():
            raise ValueError("Cannot warm-start from an incomplete checkpoint")
        state_path = path / "training_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            cfg = self._env.config
            if (state["track"], state["car"], state["state_dim"], state["action_dim"]) != (
                    cfg.track, cfg.car, self._env.observation_space.shape[0], self._env.action_space.shape[0]):
                raise ValueError("Warm-start track/car or observation/action dimensions do not match")
        self._algo._policy_net.load(str(path / "policy_net.pth"))
        self._warm_start_min_replay = max(self._start_steps, self._batch_size + self._algo.nstep)
        self._start_steps = 0  # use the transferred actor while collecting fresh experience
        self._warm_start_source = str(path.resolve())

    def update_model(self):
        if len(self._replay_buffer) < max(self._batch_size, self._warm_start_min_replay):
            return None
        return super().update_model()

    def save(self, path, save_buffer=True):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        marker = path / "INCOMPLETE"
        marker.write_text("Checkpoint write in progress; do not resume this directory.\n")
        super().save(path, save_buffer=save_buffer)
        if save_buffer:
            import torch
            algo = self._algo
            torch.save({"policy_optim": algo._policy_optim.state_dict(),
                        "q_optim": algo._q_optim.state_dict(),
                        "alpha_optim": algo._alpha_optim.state_dict(),
                        "log_alpha": algo._log_alpha.detach(),
                        "learning_steps": algo._learning_steps}, path / "optimizer_state.pt")
        cfg = self._env.config
        state = {"steps": self._steps, "episodes": self._episodes,
                 "start_steps": self._start_steps, "best_progress_m": self._env.best_progress_m,
                 "track": cfg.track, "car": cfg.car,
                 "state_dim": self._env.observation_space.shape[0],
                 "action_dim": self._env.action_space.shape[0],
                 "best_reward": float(self.best_reward) if math.isfinite(self.best_reward) else None,
                 "warm_start_min_replay": self._warm_start_min_replay,
                 "warm_start_source": self._warm_start_source,
                 "reference_kind": self._env.reference_kind}
        pending = path / "training_state.json.tmp"
        pending.write_text(json.dumps(state, indent=2))
        pending.replace(path / "training_state.json")
        marker.unlink()

    def load(self, path, load_buffer=True):
        if (Path(path) / "INCOMPLETE").exists():
            raise ValueError("This checkpoint write did not finish. Select another checkpoint.")
        run = next((p for p in Path(path).resolve().parents if (p / "config.yml").exists()), None)
        if run is not None and self.task_config is not None:
            if training_signature(load_config(run / "config.yml")) != training_signature(self.task_config):
                raise ValueError("Checkpoint reference/reward/steering configuration differs. "
                                 "Use --warm-start to transfer policy weights with fresh replay.")
        state_path = Path(path) / "training_state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else None
        if state is not None:
            cfg = self._env.config
            if (state["track"], state["car"]) != (cfg.track, cfg.car):
                raise ValueError("The checkpoint was trained for a different track/car.")
            if (state["state_dim"], state["action_dim"]) != (
                    self._env.observation_space.shape[0], self._env.action_space.shape[0]):
                raise ValueError("The checkpoint observation/action dimensions do not match this environment.")
        super().load(str(Path(path)) + "/", load_buffer=load_buffer)
        if state is not None:
            self._steps, self._episodes = state["steps"], state["episodes"]
            self._env.best_progress_m = state["best_progress_m"]
            if state.get("best_reward") is not None:
                self.best_reward = state["best_reward"]
            self._warm_start_min_replay = state.get("warm_start_min_replay", 0)
            self._warm_start_source = state.get("warm_start_source")
        optimizer_path = Path(path) / "optimizer_state.pt"
        if optimizer_path.exists():
            import torch
            algo = self._algo
            saved = torch.load(optimizer_path, map_location=self._device)
            algo._policy_optim.load_state_dict(saved["policy_optim"])
            algo._q_optim.load_state_dict(saved["q_optim"])
            algo._alpha_optim.load_state_dict(saved["alpha_optim"])
            with torch.no_grad():
                algo._log_alpha.copy_(saved["log_alpha"])
            algo._alpha = algo._log_alpha.detach().exp()
            algo._learning_steps = saved["learning_steps"]
        if load_buffer and hasattr(self._replay_buffer, "_nstep_buffer"):
            # The game resets on resume: pending returns from the old episode must not
            # be mixed with observations from the new spawn (e.g. after Ctrl+C).
            self._replay_buffer._nstep_buffer.reset()
        if load_buffer and state is not None:
            self._start_steps = state["start_steps"]
        elif not load_buffer:
            # Periodic checkpoints save weights only. Fill fresh replay before gradient updates.
            self._start_steps = self._steps + max(self._start_steps, self._batch_size + self._algo.nstep)
