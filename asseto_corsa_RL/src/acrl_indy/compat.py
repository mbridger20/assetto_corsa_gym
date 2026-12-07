"""Notebook-proven control/grid fixes, installed without editing the upstream submodule.

Call install() before creating a real client. The upstream Agent closes its client after
every episode, so joystick updates must reacquire a released device on the next reset.
"""
from __future__ import annotations

import ast
import ctypes
import os
import socket
import time

import numpy as np

_installed = False


def install():
    global _installed
    if _installed:
        return
    from AssettoCorsaEnv import ac_client, ac_env, track, track_occupancy_grid
    from AssettoCorsaPlugin.plugins.sensors_par import car_control

    class ManagedVJoy(car_control.vJoy):
        def __init__(self, reference=1):
            super().__init__(reference)
            if os.name == "nt":
                self.dll.AcquireVJD.argtypes = [ctypes.c_uint]
                self.dll.AcquireVJD.restype = ctypes.c_int
                self.dll.RelinquishVJD.argtypes = [ctypes.c_uint]
                self.dll.RelinquishVJD.restype = None
                self.dll.UpdateVJD.argtypes = [ctypes.c_uint, ctypes.c_void_p]
                self.dll.UpdateVJD.restype = ctypes.c_int

        def open(self):
            if self.acquired:
                return True
            if super().open():
                return True
            owner = ""
            if os.name == "nt" and hasattr(self.dll, "GetOwnerPid"):
                owner = f"; owner PID {self.dll.GetOwnerPid(self.reference)}"
            raise RuntimeError(
                f"Cannot acquire vJoy device {self.reference}{owner}. "
                "Close test_client/test_gym controls or shut down their kernels, "
                "and close any vJoy feeder before starting this run."
            )

        def close(self):
            if self.acquired:
                if os.name == "nt":
                    self.dll.RelinquishVJD(self.reference)
                else:
                    super().close()
                self.acquired = False
            return True

        def update(self, position):
            self.open()
            if os.name == "nt":
                ok = self.dll.UpdateVJD(self.reference, ctypes.create_string_buffer(position))
            else:
                ok = super().update(position)
            if not ok:
                raise RuntimeError("vJoy update failed; the game is not receiving driving controls.")
            return True

    class ManagedClient(ac_client.Client):
        connection_timeout_s = 10.0

        def setup_connection(self):
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.settimeout(1.0)
            deadline = time.monotonic() + self.connection_timeout_s
            while time.monotonic() < deadline:
                self.reply_to_server("connect")
                try:
                    data, _ = self.socket.recvfrom(ac_client.MAX_MSG_SIZE)
                    if data.decode() == "identified":
                        self.get_servers_input()
                        return
                except socket.timeout:
                    pass
            raise TimeoutError("No AC telemetry handshake. Start the driving session and enable sensors_par.")

        def get_servers_input(self):
            if self.socket is None:
                return
            deadline = time.monotonic() + self.connection_timeout_s
            while time.monotonic() < deadline:
                try:
                    data, _ = self.socket.recvfrom(ac_client.MAX_MSG_SIZE)
                except socket.timeout:
                    continue
                data = data.decode()
                if data == "identified":
                    continue
                if data == "disconnect":
                    raise ConnectionError("The AC plugin disconnected the client.")
                self.state.update(ast.literal_eval(data))
                if self.screen_capture_enable:
                    _, _, self.current_image = self.camera.get_active_image()
                return
            raise TimeoutError("AC telemetry stopped. Check that the game is running and unpaused.")

        def close(self):
            try:
                if not self.vjoy_executed_by_server:
                    local = self.controls.local_controls
                    if local.vj.acquired:
                        try:
                            self.controls.set_defaults()
                            self.controls.apply_local_controls()
                        finally:
                            local.close()
                self.reply_to_server("disconnect")
            finally:
                if self.socket is not None:
                    self.socket.close()
                self.socket = None

    class LeanOccupancyGrid(track_occupancy_grid.TrackOccupancyGrid):
        def get_grid_points(self):
            # __init__ only uses the axis lengths; preserve full points for explicit debug calls.
            if not hasattr(self, "grid_map"):
                return (None, np.arange(self.min_x, self.max_x, self.cell_size),
                        np.arange(self.min_y, self.max_y, self.cell_size))
            return super().get_grid_points()

    car_control.vJoy = ManagedVJoy
    ac_client.Client = ManagedClient
    ac_env.Client = ManagedClient
    track.TrackOccupancyGrid = LeanOccupancyGrid
    _installed = True
