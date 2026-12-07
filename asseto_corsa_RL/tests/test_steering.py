from types import SimpleNamespace

import numpy as np
import pytest

from acrl_indy.config import load_config
from acrl_indy.steering import SteeringFilter


def controls(speed=0, relative=True):
    env = SimpleNamespace(ctrl_rate=25, steering_scale_factor=450.0, max_steer_rate=450.0,
                          state={"speed": speed}, current_actions=np.array([0., -1., -1.]),
                          controls_min_values=np.array([-.712, -1., -1.]),
                          controls_max_values=np.array([.712, 1., 1.]), use_relative_actions=relative)
    limits = np.array([450 / 25 / 450, .48, .48])
    env.preprocess_actions = lambda action, current: np.clip(
        current + action * limits if relative else action, env.controls_min_values, env.controls_max_values)
    return env


def test_steering_chatter_attenuated_without_filtering_pedals():
    env = controls()
    filt = SteeringFilter(load_config().steering, env)
    changes = []
    for i in range(100):
        action = np.array([1 if i % 2 else -1, .25, -.5])
        command = filt.apply(action, env)
        assert np.array_equal(action[1:], command[1:])
        updated = env.preprocess_actions(command, env.current_actions)
        changes.append(updated[0] - env.current_actions[0])
        env.current_actions = updated
    assert np.sqrt(np.mean(np.square(changes))) < .3 * filt.base_delta


@pytest.mark.parametrize("relative", [True, False])
def test_high_speed_steering_rate_cap_and_no_windup(relative):
    env = controls(speed=50, relative=relative)
    filt = SteeringFilter(load_config().steering, env)
    for _ in range(200):
        before = env.current_actions.copy()
        command = filt.apply(np.array([1., .2, -.2]), env)
        env.current_actions = env.preprocess_actions(command, before)
        rate = abs(env.current_actions[0] - before[0]) * env.steering_scale_factor * env.ctrl_rate
        assert rate <= 180 + 1e-8
        assert abs(env.current_actions[0]) <= .712
    assert abs(filt.previous_delta) < 1e-9  # steering lock does not accumulate hidden state
    filt.reset()
    assert filt.previous_delta == 0


def test_deadband_and_nonfinite_input():
    env = controls()
    filt = SteeringFilter(load_config().steering, env)
    assert filt.apply(np.array([.01, .2, -.2]), env)[0] == 0
    with pytest.raises(ValueError, match="finite"):
        filt.apply(np.array([np.nan, 0., 0.]), env)
