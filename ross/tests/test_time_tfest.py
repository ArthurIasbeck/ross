import control as ct
import numpy as np
import pytest
import scipy.signal as ss
from numpy.testing import assert_allclose

from ross.bearings.magnetic import time_tfest as time_tfest_module
from ross.bearings.magnetic.time_tfest import TimeTfestResult, _simulate, time_tfest


def _multisine(t):
    """Persistently exciting reference with a non-zero first sample."""
    return (
        1.0
        + np.sin(2 * np.pi * 3.0 * t)
        + 0.5 * np.sin(2 * np.pi * 11.0 * t)
        + 0.3 * np.sin(2 * np.pi * 27.0 * t + 1.0)
    )


def _closed_loop_foh_data(plant, controller, t, r):
    """Output y = T r and plant input u = S r of the loop, with the input linear between samples.

    ``u = r - C y`` equals ``S r`` with ``S = 1/(1 + G C)``, which is also exact for
    dynamic controllers.
    """
    y = ct.forced_response(ct.feedback(plant, controller), t, r).outputs
    u = ct.forced_response(ct.feedback(1, plant * controller), t, r).outputs
    return y, u


@pytest.fixture
def stable_plant():
    return ct.tf([2.0, 50.0], [1.0, 10.0, 400.0])


@pytest.fixture
def proportional_controller():
    return ct.tf([1.0], [1.0])


@pytest.mark.parametrize(("hold", "interp"), [("zoh", False), ("foh", True)])
def test_simulate_matches_scipy_lsim(hold, interp):
    rng = np.random.default_rng(3)
    n = 5
    A = rng.normal(size=(n, n))
    A -= (np.max(np.linalg.eigvals(A).real) + 2.0) * np.eye(n)
    B = rng.normal(size=(n, 1))
    C = rng.normal(size=(2, n))
    D = rng.normal(size=(2, 1))
    Ts = 1e-3
    t = np.arange(2000) * Ts
    u = 3.0 + np.sin(2 * np.pi * 40.0 * t)

    expected = ss.lsim((A, B, C, D), u, t, interp=interp)[1]
    actual = _simulate(A, B, C, D, Ts, u, hold).T

    assert_allclose(actual, expected, rtol=1e-9, atol=1e-9 * np.max(np.abs(expected)))


def test_recovers_stable_plant_from_foh_closed_loop_data(
    stable_plant, proportional_controller
):
    t = np.linspace(0.0, 2.0, 4001)
    r = _multisine(t)
    y, u = _closed_loop_foh_data(stable_plant, proportional_controller, t, r)
    assert u[0] != 0.0

    result = time_tfest(
        t, u, y, 2, 1, controller=proportional_controller, r=r, hold="foh"
    )

    assert isinstance(result, TimeTfestResult)
    assert_allclose(result.denominator, [1.0, 10.0, 400.0], rtol=1e-6)
    assert_allclose(result.numerator, [0.0, 2.0, 50.0], rtol=1e-6, atol=1e-6)
    assert result.fit_percent > 99.99
    assert result.stable
    assert result.closed_loop_stable


def test_recovers_unstable_plant_from_foh_closed_loop_data(proportional_controller):
    plant = ct.tf([5e4], [1.0, 80.0, -24000.0])
    t = np.linspace(0.0, 2.0, 20001)
    r = _multisine(t)
    y, u = _closed_loop_foh_data(plant, proportional_controller, t, r)

    result = time_tfest(
        t, u, y, 2, 0, controller=proportional_controller, r=r, hold="foh"
    )

    assert_allclose(result.denominator, [1.0, 80.0, -24000.0], rtol=1e-6)
    assert_allclose(result.numerator, [0.0, 0.0, 5e4], rtol=1e-6)
    assert not result.stable
    assert result.closed_loop_stable


def test_recovers_plant_from_zoh_closed_loop_data(
    stable_plant, proportional_controller
):
    Ts = 1e-3
    t = np.arange(0.0, 2.0, Ts)
    r = _multisine(t)
    T_cl = ct.c2d(ct.feedback(stable_plant, proportional_controller), Ts, method="zoh")
    S_cl = ct.c2d(
        ct.feedback(1, stable_plant * proportional_controller), Ts, method="zoh"
    )
    y = ct.forced_response(T_cl, t, r).outputs
    u = ct.forced_response(S_cl, t, r).outputs

    result = time_tfest(
        t, u, y, 2, 1, controller=proportional_controller, r=r, hold="zoh"
    )

    assert_allclose(result.denominator, [1.0, 10.0, 400.0], rtol=1e-6)
    assert_allclose(result.numerator, [0.0, 2.0, 50.0], rtol=1e-6, atol=1e-6)


def test_wrong_hold_biases_estimate(stable_plant, proportional_controller):
    t = np.linspace(0.0, 2.0, 4001)
    r = _multisine(t)
    y, u = _closed_loop_foh_data(stable_plant, proportional_controller, t, r)

    right = time_tfest(
        t, u, y, 2, 1, controller=proportional_controller, r=r, hold="foh"
    )
    wrong = time_tfest(
        t, u, y, 2, 1, controller=proportional_controller, r=r, hold="zoh"
    )

    assert right.fit_percent > wrong.fit_percent
    assert abs(wrong.denominator[1] - 10.0) > 1e3 * abs(right.denominator[1] - 10.0)


def test_to_tf_gives_the_same_frequency_response(stable_plant, proportional_controller):
    t = np.linspace(0.0, 2.0, 4001)
    r = _multisine(t)
    y, u = _closed_loop_foh_data(stable_plant, proportional_controller, t, r)
    result = time_tfest(
        t, u, y, 2, 1, controller=proportional_controller, r=r, hold="foh"
    )

    s = 1j * np.array([1.0, 10.0, 100.0])
    expected = np.polyval(result.numerator, s) / np.polyval(result.denominator, s)
    tf = result.to_tf()
    actual = np.array([ct.evalfr(tf, si) for si in s])

    assert_allclose(actual, expected, rtol=1e-9)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hold": "linear"}, "hold must be 'zoh' or 'foh'."),
        ({"n_poles": 1, "n_zeros": 2}, "Requires 0 <= n_zeros <= n_poles."),
        ({"n_poles": 0, "n_zeros": 0}, "n_poles must be at least 1."),
        ({"init_method": "de"}, "init_method must be 'svf', 'iv' or 'all'."),
        ({"controller": None}, "controller and r are required"),
    ],
)
def test_invalid_arguments_raise_value_error(kwargs, message, proportional_controller):
    t = np.linspace(0.0, 1.0, 101)
    r = _multisine(t)
    y = 0.1 * r
    u = r - 0.1 * y
    call = {
        "n_poles": 2,
        "n_zeros": 1,
        "controller": proportional_controller,
        "r": r,
        "hold": "zoh",
    }
    call.update(kwargs)

    with pytest.raises(ValueError, match=message):
        time_tfest(t, u, y, call.pop("n_poles"), call.pop("n_zeros"), **call)


def test_non_uniform_time_raises_value_error(proportional_controller):
    t = np.linspace(0.0, 1.0, 101)
    t[50] += 1e-3
    r = _multisine(t)
    y = 0.1 * r
    u = r - 0.1 * y

    with pytest.raises(ValueError, match="uniformly sampled"):
        time_tfest(t, u, y, 2, 1, controller=proportional_controller, r=r)


def test_failed_initialization_message_suggests_foh(
    monkeypatch, proportional_controller
):
    t = np.linspace(0.0, 1.0, 101)
    r = _multisine(t)
    y = 0.1 * r
    u = r - 0.1 * y
    monkeypatch.setattr(time_tfest_module, "_predict", lambda *args: None)

    with pytest.raises(RuntimeError, match="hold='foh'"):
        time_tfest(t, u, y, 2, 1, controller=proportional_controller, r=r)


def test_failed_iv_candidate_message_suggests_foh(monkeypatch, proportional_controller):
    t = np.linspace(0.0, 1.0, 101)
    r = _multisine(t)
    y = 0.1 * r
    u = r - 0.1 * y
    monkeypatch.setattr(time_tfest_module, "_iv_refine", lambda *args: (None, 0))

    with pytest.raises(RuntimeError, match="No valid IV candidate.*hold='foh'"):
        time_tfest(
            t, u, y, 2, 1, controller=proportional_controller, r=r, init_method="iv"
        )


def test_excessive_order_raises_runtime_error_with_hint(
    stable_plant, proportional_controller
):
    t = np.linspace(0.0, 2.0, 4001)
    r = _multisine(t)
    y, u = _closed_loop_foh_data(stable_plant, proportional_controller, t, r)

    with pytest.raises(RuntimeError, match="lower n_poles.*hold='foh'"):
        time_tfest(t, u, y, 8, 5, controller=proportional_controller, r=r)


def test_failure_hint_does_not_repeat_foh(stable_plant, proportional_controller):
    t = np.linspace(0.0, 2.0, 4001)
    r = _multisine(t)
    y, u = _closed_loop_foh_data(stable_plant, proportional_controller, t, r)

    with pytest.raises(RuntimeError) as error:
        time_tfest(t, u, y, 8, 5, controller=proportional_controller, r=r, hold="foh")

    assert "hold='foh'" not in str(error.value)
    assert "lower n_poles" in str(error.value)
