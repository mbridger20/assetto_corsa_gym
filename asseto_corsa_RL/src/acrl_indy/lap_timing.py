"""Time a full forward lap between AC's normalized-spline start/finish crossings."""
from __future__ import annotations

import math
import time


class FlyingLapTimer:
    """First forward crossing starts timing; the next crossing after a full lap stops it.

    Lap counters can remain zero in AC hotlap sessions. Use normalized spline position
    instead, interpolate within the two telemetry samples, and prefer a freshly updated
    AC iLastTime at the finish when available. The plugin timestamp is a monotonic clock.
    """

    def __init__(self, state, track_length_m):
        self.track_length_m = float(track_length_m)
        self.clock_channel = next((k for k in ("timestamp_ac", "timestamp_env") if k in state), None)
        self.previous = self._sample(state)
        self.started = self.finished = False
        self.start_timestamp = self.finish_timestamp = None
        self.progress_fraction = 0.0
        self.lap_time_s = None
        self.timing_source = None
        self.invalid_reason = None
        self.lap_invalidated = False

    def _sample(self, state):
        if "NormalizedSplinePosition" not in state:
            raise ValueError("Start/finish timing requires AC NormalizedSplinePosition telemetry")
        position = float(state["NormalizedSplinePosition"])
        stamp = float(state[self.clock_channel]) if self.clock_channel else time.perf_counter()
        if not math.isfinite(position) or not 0 <= position <= 1 or not math.isfinite(stamp):
            raise ValueError("Invalid spline position or timing telemetry")
        return {"position": position % 1.0, "timestamp": stamp,
                "last_time": float(state.get("iLastTime", 0.0)),
                "speed": max(0.0, float(state.get("speed", 0.0)))}

    @property
    def elapsed_s(self):
        if not self.started:
            return None
        if self.finished:
            return self.lap_time_s
        return max(0.0, self.previous["timestamp"] - self.start_timestamp)

    def update(self, state):
        current = self._sample(state)
        previous = self.previous
        self.previous = current
        if self.finished or self.invalid_reason:
            return None
        dt = current["timestamp"] - previous["timestamp"]
        if dt < 0:
            self.invalid_reason = "telemetry_clock_reset"
            return None
        if dt == 0:
            return None
        difference = current["position"] - previous["position"]
        advance = (difference + 0.5) % 1.0 - 0.5
        # A reset/teleport must never become a start/finish crossing. Allow generous
        # tolerance for dropped packets and slight timing/position disagreement.
        possible_distance = max(self.track_length_m * .005,
                                3 * max(previous["speed"], current["speed"]) * dt + 2)
        if abs(advance) * self.track_length_m > possible_distance:
            self.invalid_reason = "position_discontinuity"
            return None
        crossing = previous["position"] > .9 and current["position"] < .1 and advance > 0
        if crossing:
            fraction = (1.0 - previous["position"]) / advance
            crossing_time = previous["timestamp"] + fraction * dt
            if not self.started:
                self.started = True
                self.start_timestamp = crossing_time
                self.progress_fraction = current["position"]
                return "start"
            # Ignore repeated wraps caused by position jitter at the line.
            if self.progress_fraction + advance >= .9:
                self.lap_invalidated |= bool(state.get("LapInvalidated", False))
                self.finished = True
                self.finish_timestamp = crossing_time
                self.progress_fraction = 1.0
                self.lap_time_s = crossing_time - self.start_timestamp
                self.timing_source = "interpolated_" + (self.clock_channel or "client_clock")
                native = current["last_time"]
                # Compare adjacent samples: an out-lap time can arrive a frame
                # after the first crossing and remain stale throughout the timed lap.
                if math.isfinite(native) and native > 0 and native != previous["last_time"]:
                    self.lap_time_s = native / 1000.0
                    self.timing_source = "ac_iLastTime"
                return "finish"
        if self.started:
            self.progress_fraction += advance
            # The start-crossing sample can still carry the out-lap validity flag.
            # Subsequent samples describe the timed lap; the previous sample already
            # captures invalidation immediately before its finish crossing.
            self.lap_invalidated |= bool(state.get("LapInvalidated", False))
        return None
