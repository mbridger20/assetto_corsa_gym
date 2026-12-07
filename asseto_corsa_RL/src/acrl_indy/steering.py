"""Short steering-rate filter with a speed-dependent cap; no pedal filtering."""
from __future__ import annotations

import numpy as np


class SteeringFilter:
    def __init__(self, cfg, env):
        self.enabled = bool(cfg.enabled)
        self.tau = float(cfg.smoothing_time_s)
        self.deadband = float(cfg.deadband)
        self.high_speed_kmh = float(cfg.high_speed_kmh)
        self.high_speed_rate = float(cfg.high_speed_rate_deg_s)
        if (self.tau < 0 or not 0 <= self.deadband < 1 or self.high_speed_kmh <= 0
                or self.high_speed_rate <= 0 or env.max_steer_rate <= 0):
            raise ValueError("Invalid steering filter settings")
        self.dt = 1.0 / env.ctrl_rate
        self.scale = float(env.steering_scale_factor)
        self.base_rate = float(env.max_steer_rate)
        self.base_delta = self.base_rate * self.dt / self.scale
        self.alpha = 1.0 if self.tau == 0 else 1.0 - np.exp(-self.dt / self.tau)
        self.reset()

    def reset(self):
        self.previous_delta = 0.0
        self.last_rate_limit = self.base_rate

    def apply(self, action, env):
        command = np.asarray(action, dtype=np.float64).copy()
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Actions must contain three finite steering/throttle/brake values")
        if not self.enabled:
            return command
        current = env.current_actions.copy()
        target = env.preprocess_actions(command, current)
        delta = float(target[0] - current[0])
        if abs(delta) < self.deadband * self.base_delta:
            delta = 0.0
        filtered = self.previous_delta + self.alpha * (delta - self.previous_delta)
        speed_kmh = max(0.0, float(env.state.get("speed", 0.0)) * 3.6)
        mix = min(speed_kmh / self.high_speed_kmh, 1.0)
        self.last_rate_limit = min(self.base_rate, (1.0 - mix) * self.base_rate + mix * self.high_speed_rate)
        max_delta = self.last_rate_limit * self.dt / self.scale
        filtered = float(np.clip(filtered, -max_delta, max_delta))
        absolute = float(np.clip(current[0] + filtered, env.controls_min_values[0], env.controls_max_values[0]))
        self.previous_delta = absolute - float(current[0])  # no windup at the steering lock
        if env.use_relative_actions:
            command[0] = self.previous_delta / self.base_delta
        else:
            command[0] = absolute
        return command
