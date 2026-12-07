"""Selected-reference reward and steering wrapper around upstream's AssettoCorsaEnv.

Per step:
    r = progress reward - lateral penalty - steering change/rate/jerk penalties
Terminates (on top of upstream's out-of-track and low-speed rules) when |reference lateral| > threshold.
The class name is retained for existing imports; reference_kind controls the actual target and logs.

Upstream's Agent drives the env as: set_actions(a); step(None); ...; close() at the end of every
episode (close() returns episode stats). It also reads env._max_episode_steps and env.states.
So this wrapper forwards every attribute, and writes its reward back into env.state/env.states so
upstream's parquet logs, summary.csv and "best_reward" checkpointing all see our reward.
"""
from __future__ import annotations

import numpy as np

from .centerline import Centerline
from .metrics import EpisodeTracker
from .steering import SteeringFilter


class CenterlineRewardWrapper:
    def __init__(self, env, centerline: Centerline, reward_cfg, summary_writer=None,
                 steering_cfg=None, reference_kind="centerline"):
        self.env = env
        self.cl = centerline
        self.w_progress = float(reward_cfg.w_progress)
        self.w_lat = float(reward_cfg.w_lat)
        self.w_dsteer = float(reward_cfg.w_dsteer)
        self.w_steer_rate = float(reward_cfg.get("w_steer_rate", 0.0))
        self.w_steer_jerk = float(reward_cfg.get("w_steer_jerk", 0.0))
        self.lat_limit = float(reward_cfg.lateral_termination_m)
        self.term_penalty = float(reward_cfg.get("termination_penalty", 0.0))
        self.writer = summary_writer
        self.tracker = None
        self.best_progress_m = 0.0
        self.best_lap_lat_rms = None
        self.episodes = 0
        self._closed = False
        self._last_stats = None
        self.stop_requested = None
        self.reference_kind = reference_kind
        self.steering_filter = SteeringFilter(steering_cfg, env) if steering_cfg is not None else None
        self._steering_rates = []
        self._previous_rate = 0.0
        self._policy_action = np.zeros(3)
        self.terminate_on_reference_lap = True

    # Everything not defined here (set_actions, states, observation_space, _max_episode_steps,
    # seed, recover_car, client, ...) goes to the upstream env.
    def __getattr__(self, name):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        self._check_stop()
        self._closed = False
        obs = self.env.reset(*args, **kwargs)
        st = self.env.state
        s, lat, idx = self.cl.project((st["world_position_x"], st["world_position_y"]))
        self._idx, self._s = idx, s
        self._prev_steer = float(self.env.current_actions[0])
        self._previous_rate = 0.0
        self._steering_rates = []
        self._policy_action = np.zeros(3)
        if self.steering_filter is not None:
            self.steering_filter.reset()
        self.tracker = EpisodeTracker(self.cl.length)
        return obs

    def _check_stop(self):
        if self.stop_requested is not None and self.stop_requested():
            raise KeyboardInterrupt("Training stop requested")

    def set_actions(self, action):
        self._check_stop()
        command = self.steering_filter.apply(action, self.env) if self.steering_filter is not None else action
        self._policy_action = np.asarray(action).copy()
        return self.env.set_actions(command)

    def step(self, action=None):
        if action is not None:
            self.set_actions(action)
        obs, upstream_reward, done, info = self.env.step(None)
        st = self.env.state

        s, lat, self._idx = self.cl.project((st["world_position_x"], st["world_position_y"]), hint=self._idx)
        progress = Centerline.progress_delta(s, self._s, self.cl.length)
        self._s = s
        steer = float(self.env.current_actions[0])
        dsteer = steer - self._prev_steer
        self._prev_steer = steer
        rate = dsteer * self.env.steering_scale_factor * self.env.ctrl_rate
        normalized_rate = rate / self.env.max_steer_rate
        normalized_jerk = (rate - self._previous_rate) / self.env.max_steer_rate
        self._previous_rate = rate
        self._steering_rates.append(rate)

        r_prog = self.w_progress * progress
        r_lat = -self.w_lat * lat * lat
        r_steer = -self.w_dsteer * dsteer * dsteer
        r_rate = -self.w_steer_rate * normalized_rate**2
        r_jerk = -self.w_steer_jerk * normalized_jerk**2
        reward = r_prog + r_lat + r_steer + r_rate + r_jerk

        if abs(lat) > self.lat_limit and not done:
            done = 1
            info["terminated"] = True
            info["termination_reason"] = "lateral_error"
        if done and info.get("terminated"):
            reward -= self.term_penalty
            info.setdefault("termination_reason", "out_of_track" if st.get("out_of_track") else "upstream")

        self.tracker.add(progress, lat, bool(st.get("out_of_track", 0)), st.get("speed", 0.0))
        info["lateral_error"] = lat
        info["centerline_s"] = s
        info["reference_s"] = s
        info["progress_m"] = self.tracker.progress_m
        info["lap_completed"] = self.tracker.lap_completed
        if self.terminate_on_reference_lap and self.tracker.lap_completed and not done:
            done = True
            info["terminated"] = True
            info["termination_reason"] = "lap_completed"
        if not done and self.env.ep_steps >= self.env._max_episode_steps:
            done = True
            info["termination_reason"] = "time_limit"
            info["TimeLimit.truncated"] = True
            # The legacy Agent uses this flag to flush n-step returns. Its horizon
            # check still masks the transition's terminal bit, preserving bootstrapping.
            info["terminated"] = True

        # Make upstream's own logging see our reward and components.
        rec = {"reward": reward, "r_progress": r_prog, "r_lat": r_lat, "r_dsteer": r_steer,
               "r_steer_rate": r_rate, "r_steer_jerk": r_jerk, "steer_rate_deg_s": rate,
               "steer_rate_limit_deg_s": (self.steering_filter.last_rate_limit if self.steering_filter is not None
                                           else self.env.max_steer_rate),
               "policy_action_0": float(self._policy_action[0]),
               "lateral_error": lat, "centerline_s": s, "reference_s": s,
               "progress_m": self.tracker.progress_m}
        st.update(rec)
        self.env.ep_reward += reward - upstream_reward
        st["done"] = int(done)
        if self.env.states:
            self.env.states[-1].update(rec)
            self.env.states[-1]["done"] = int(done)
        return obs, reward, done, info

    def close(self):
        if self._closed:
            return self._last_stats
        self._closed = True
        # An exception in stats/logging must still release the virtual controller.
        try:
            stats = self.env.close()
        finally:
            self.env.client.close()
        self._last_stats = stats
        if self.tracker is None or not self.tracker.steps:
            return stats
        m = self.tracker.metrics()
        self.episodes += 1
        self.best_progress_m = max(self.best_progress_m, m["progress_m"])
        if m["lap_completed"]:
            rms = m["lap_lat_rms"]
            self.best_lap_lat_rms = rms if self.best_lap_lat_rms is None else min(self.best_lap_lat_rms, rms)
        m["best_progress_m"] = self.best_progress_m
        rates = np.asarray(self._steering_rates)
        moving = rates[np.abs(rates) > 5.0]  # ignore tiny wheel movement when counting chatter
        m["steer_rate_rms_deg_s"] = float(np.sqrt(np.mean(rates**2))) if len(rates) else 0.0
        m["steer_rate_max_deg_s"] = float(np.max(np.abs(rates))) if len(rates) else 0.0
        m["steer_reversals_per_second"] = float(np.sum(moving[1:] * moving[:-1] < 0)
                                                / (self.tracker.steps / self.env.ctrl_rate))
        if isinstance(stats, dict):
            stats.update(m)
        if self.writer is not None:
            step = getattr(self.env, "total_steps", self.episodes)
            for k in ("progress_m", "lat_rms", "lat_max", "oot_events", "lap_completed", "speed_mean"):
                self.writer.add_scalar(f"{self.reference_kind}/{k}", float(m[k]), step)
            self.writer.add_scalar(f"{self.reference_kind}/best_progress_m", self.best_progress_m, step)
            for k in ("steer_rate_rms_deg_s", "steer_rate_max_deg_s", "steer_reversals_per_second"):
                self.writer.add_scalar(f"steering/{k}", m[k], step)
            if self.best_lap_lat_rms is not None:
                self.writer.add_scalar(f"{self.reference_kind}/best_lap_lat_rms", self.best_lap_lat_rms, step)
            self.writer.flush()
        self.tracker = None
        return stats
