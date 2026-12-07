"""Train upstream SAC (algorithm/discor) on the selected reference line.

    python -m acrl_indy.train                         # configs/monza.yml
    python -m acrl_indy.train Agent.num_steps=50000   # dotlist overrides
    python -m acrl_indy.train --load_path runs/<run>/model/checkpoints/step_00100000
    python -m acrl_indy.train --continuous --resume-latest

Mirrors upstream train.py, with these differences: our config/env factory (centerline reward
wrapper), CPU allowed, outputs under runs/, and a stall check (CLAUDE.md Phase 5): if the best
episode progress is still below `train.stall_min_progress_m` after `train.stall_check_steps`,
finite training stops so the run can be diagnosed with scripts/diagnose.py. Explicit continuous
mode keeps exploring until stopped, warns about stalls, and saves rotating recovery checkpoints.
"""
from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from .config import load_config
from .checkpoints import latest_checkpoint
from .envs import make_env
from .paths import RUNS, add_upstream_to_path
from .session import check_session

logger = logging.getLogger(__name__)


def pick_device(name):
    import torch

    if name not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use device=cpu or device=auto.")
    if name == "cpu" or (name == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    return torch.device("cuda")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--load_path", default=None, help="model dir to resume from (loads replay_buffer.pkl if present)")
    resume.add_argument("--resume-latest", action="store_true", help="resume the most recently saved compatible checkpoint")
    resume.add_argument("--warm-start", default=None, help="transfer policy weights only; collect fresh replay for a changed task")
    p.add_argument("--continuous", action="store_true", help="train until Ctrl+C or a stop file; ignore step budget")
    p.add_argument("--stop-file", default=None, help="stop and save when this file exists (default: runs/STOP_TRAINING)")
    p.add_argument("overrides", nargs=argparse.REMAINDER)
    args = p.parse_args()

    cfg = load_config(args.config, args.overrides)
    continuous = bool(args.continuous or cfg.train.get("continuous", False))
    cfg.train.continuous = continuous
    if not continuous and cfg.Agent.num_steps < 1:
        raise ValueError("Agent.num_steps must be positive")
    recovery_interval = int(cfg.train.recovery_interval_steps)
    if continuous and recovery_interval < 1:
        raise ValueError("train.recovery_interval_steps must be positive")
    if continuous:
        # Use bounded rotating checkpoints, including replay, instead of accumulating
        # a weights-only directory every checkpoint_freq steps indefinitely.
        cfg.Agent.checkpoint_freq = 0
        cfg.Agent.log_interval = 1
    stop_file = Path(args.stop_file).resolve() if args.stop_file else RUNS / "STOP_TRAINING"
    if stop_file.exists():
        raise ValueError(f"Stop file already exists: {stop_file}. Remove it before starting training.")
    resume_path = args.load_path or (latest_checkpoint(RUNS, cfg) if args.resume_latest else None)
    check_session(cfg)
    add_upstream_to_path()
    import common.logging_config as logging_config
    import common.misc as misc
    from .agent import TrainingAgent
    from discor.algorithm import SAC
    from torch.utils.tensorboard import SummaryWriter

    work_dir = RUNS / f"{datetime.now():%Y%m%d_%H%M%S_%f}_sac"
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(work_dir) + os.sep
    logging_config.create_logging(level=logging.DEBUG, file_name=str(work_dir / "log.log"))
    logging.getLogger().setLevel(logging.INFO)
    misc.get_system_info()
    OmegaConf.save(cfg, work_dir / "config.yml")
    logger.info("work_dir: %s", work_dir)
    logger.info("mode: %s; stop file: %s", "continuous" if continuous else "finite", stop_file)
    if args.resume_latest and resume_path is None:
        logger.info("No compatible checkpoint found; starting a new policy.")

    writer = SummaryWriter(log_dir=str(work_dir / "summary_reference"))
    env = agent = None
    ready = False
    try:
        env = make_env(cfg, work_dir, summary_writer=writer)
        env.stop_requested = stop_file.exists
        device = pick_device(cfg.device)
        logger.info("device: %s", device)
        algo = SAC(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0],
                   device=device, seed=cfg.seed, **OmegaConf.to_container(cfg.SAC))
        agent = TrainingAgent(env=env, test_env=env, algo=algo, log_dir=cfg.work_dir, device=device, seed=cfg.seed,
                      **cfg.Agent, wandb_logger=None, task_config=cfg)
        if args.warm_start:
            agent.warm_start_policy(args.warm_start)
            logger.info("Transferred policy from %s; new replay/critics, learning after %d fresh samples",
                        args.warm_start, agent._warm_start_min_replay)
        if resume_path:
            load_path = os.path.abspath(resume_path) + os.sep
            agent.load(load_path, load_buffer=os.path.exists(load_path + "replay_buffer.pkl"))
            logger.info("Resumed %s at %d total steps", load_path, agent._steps)
        ready = True

        stall_checked = False
        next_recovery = agent._steps + recovery_interval
        recovery_slot = 0
        episode_horizon = env._max_episode_steps
        while continuous or agent._steps < cfg.Agent.num_steps:
            # Upstream runs to episode end. Shorten the last episode to honor the requested budget.
            env.env._max_episode_steps = (episode_horizon if continuous else
                                         min(episode_horizon, cfg.Agent.num_steps - agent._steps))
            before = agent._steps
            agent.train_episode()
            if agent._steps == before:
                raise RuntimeError("Training received no transitions. Check the AC telemetry connection.")
            agent._writer.flush()
            if continuous and agent._steps >= next_recovery:
                recovery = Path(agent._model_dir) / f"recovery_{recovery_slot}"
                agent.save(recovery, save_buffer=True)
                recovery_slot = 1 - recovery_slot
                next_recovery = agent._steps + recovery_interval
            if not stall_checked and agent._steps >= cfg.train.stall_check_steps:
                stall_checked = True
                if env.best_progress_m < cfg.train.stall_min_progress_m:
                    logger.warning(
                        "STALL: best episode progress %.0f m after %d steps (< %.0f m). %s Diagnose: "
                        "python scripts/diagnose.py %s", env.best_progress_m, agent._steps,
                        cfg.train.stall_min_progress_m,
                        "Continuing in continuous mode." if continuous else "Stopping.", work_dir)
                    if not continuous:
                        break
    except KeyboardInterrupt:
        logger.info("Stop requested; saving and releasing controls")
    finally:
        try:
            if env is not None:
                env.close()
            if agent is not None and ready:
                final = os.path.join(agent._model_dir, "final")
                agent.save(final, save_buffer=cfg.train.get("save_replay_buffer", True))
                logger.info("Saved %s", final)
        finally:
            if env is not None:
                env.client.close()
            if agent is not None:
                agent._writer.close()
            writer.close()


if __name__ == "__main__":
    main()
