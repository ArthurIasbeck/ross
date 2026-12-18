import warnings
from types import SimpleNamespace

import control as ct
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from scipy.signal import lsim

import ross.bearings.magnetic.system_identification as system_identification
from ross.bearings.magnetic.system_identification import (
    SystemIdentification,
    get_chirp_ident_disturbance,
    get_ident_disturbance,
    get_prbs_ident_disturbance,
)

MIN_FREQUENCY = 1.0
MAX_FREQUENCY = 1000.0


def _second_order(zero_frequency, pole_frequency, damping=0.02):
    """Return a flexible mode with unit static gain."""
    wz, wp = zero_frequency, pole_frequency
    return ct.tf(
        np.array([1.0, 2 * damping * wz, wz**2]) / wz**2,
        np.array([1.0, 2 * damping * wp, wp**2]) / wp**2,
    )


def _known_plant():
    """Return an unstable plant with 8 poles and 5 zeros, in m/A."""
    rigid_body = ct.tf([1e-5 * 120.0**2], [1.0, 0.0, -(120.0**2)])
    actuator = ct.tf([1 / 5000.0, 1.0], np.poly([-3000.0, -7000.0]) / 2.1e7)
    factors = [
        rigid_body,
        _second_order(700.0, 750.0),
        _second_order(2000.0, 2100.0),
        actuator,
    ]
    plant = ct.ss(factors[0])
    for factor in factors[1:]:
        plant = plant * ct.ss(factor)
    return plant


def _known_bearing():
    """Return a controller that stabilizes the known plant."""
    controller = 3e5 * ct.tf([1 / 100.0, 1.0], [1 / 4000.0, 1.0])
    return SimpleNamespace(get_analog_controller=lambda: controller)


def _zoh_response(system, t, d):
    """Response of ``system`` to ``d``, with each sample of ``d`` held over its interval."""
    sys = ct.ss(system)
    _, y, _ = lsim((sys.A, sys.B, sys.C, sys.D), U=d, T=t, interp=False)
    return y


def _closed_loop_displacement(t, d):
    loop = _known_plant() * ct.ss(_known_bearing().get_analog_controller())
    closed_loop = -ct.feedback(loop, 1)
    assert np.all(closed_loop.poles().real < 0)
    return _zoh_response(closed_loop, t, d)


@pytest.fixture(scope="module")
def freq_identification():
    # A shorter chirp increases the spectral leakage, and the fit of a model of
    # this order may then include spurious unstable poles.
    t, d = get_chirp_ident_disturbance(5e-5, 20.0, 1e-5, MIN_FREQUENCY, MAX_FREQUENCY)
    y = _closed_loop_displacement(t, d)
    identification = SystemIdentification(None, y, t, d_ref=d, bearing=_known_bearing())
    model, fitness, y_model = identification.identify(
        "freq",
        n_poles=8,
        n_zeros=5,
        min_frequency=MIN_FREQUENCY,
        max_frequency=MAX_FREQUENCY,
    )
    return identification, model, fitness, y_model


def test_chirp_disturbance():
    t, u = get_chirp_ident_disturbance(1e-4, 2.0, 1e-5, 1.0, 100.0)

    assert t.size == u.size == 20001
    assert t[0] == 0
    assert_allclose(t[-1], 2.0)
    assert_allclose(u[0], 0, atol=1e-18)
    assert_allclose(np.max(np.abs(u)), 1e-5, rtol=1e-3)


@pytest.mark.parametrize(
    "dt, duration, min_frequency, max_frequency",
    [
        (0.0, 1.0, 1.0, 10.0),
        (1e-3, 0.0, 1.0, 10.0),
        (1e-3, 1.0, 0.0, 10.0),
        (1e-3, 1.0, 10.0, 10.0),
        (1e-3, 1.0, 20.0, 10.0),
    ],
)
def test_chirp_disturbance_rejects_invalid_input(
    dt, duration, min_frequency, max_frequency
):
    with pytest.raises(ValueError):
        get_chirp_ident_disturbance(dt, duration, 1.0, min_frequency, max_frequency)


def test_chirp_disturbance_warns_above_nyquist():
    with pytest.warns(UserWarning, match="Nyquist"):
        get_chirp_ident_disturbance(1e-3, 1.0, 1.0, 1.0, 501.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_chirp_ident_disturbance(1e-3, 1.0, 1.0, 1.0, 500.0)


@pytest.mark.parametrize(
    "method, expected",
    [("freq", "chirp"), ("FREQ", "chirp"), ("time", "prbs")],
)
def test_ident_disturbance_dispatches_by_method(monkeypatch, method, expected):
    for name in ("chirp", "prbs"):
        monkeypatch.setattr(
            system_identification,
            f"get_{name}_ident_disturbance",
            lambda dt, name=name, **kwargs: (name, dt, kwargs),
        )

    assert get_ident_disturbance(0.1, method, option=1) == (
        expected,
        0.1,
        {"option": 1},
    )


def test_prbs_disturbance():
    t, u = get_prbs_ident_disturbance(
        0.01, changing_time=0.2, steady_time=0.5, n_steps=3, step_amplitude=2.0
    )

    assert t.size == u.size
    assert_allclose(np.diff(t), 0.01)
    assert u[0] == 0
    assert 0 < np.max(np.abs(u)) <= 2.0


def test_freq_recovers_known_plant(freq_identification):
    identification, model, fitness, y_model = freq_identification
    data = identification.freq_data
    plant_freq = _known_plant()(2j * np.pi * data["f"])

    # The zero-order hold of the simulation and the spectral leakage limit the
    # accuracy near the upper limit of the chirp.
    inner = (data["f"] > 5) & (data["f"] < 500)
    assert_allclose(data["open_loop_freq"][inner], plant_freq[inner], rtol=0.02)
    assert_allclose(model(2j * np.pi * data["f"])[inner], plant_freq[inner], rtol=0.02)

    unstable_poles = [pole for pole in model.poles() if pole.real > 0]
    assert len(unstable_poles) == 1
    assert_allclose(unstable_poles[0], 120.0, rtol=0.01)
    assert len(model.poles()) == 8
    assert len(model.zeros()) == 5

    # The fitness is the frequency-domain fit of the open-loop response. No time
    # response is predicted on the chirp, which is validated with the PRBS instead.
    assert fitness > 99
    assert_allclose(fitness, identification.result.fit_percent)
    assert y_model is None


def test_freq_fits_only_the_chirp_range(freq_identification, monkeypatch):
    identification, *_ = freq_identification
    reduced = SystemIdentification(
        None,
        identification.y_ref,
        identification.t_ref,
        d_ref=identification.d_ref,
        bearing=identification.bearing,
    )
    fitted = {}
    original_tfest = system_identification.tfest

    def spy_tfest(w, G, n_poles, n_zeros, **kwargs):
        fitted.update(w=w, options=kwargs)
        return original_tfest(w, G, n_poles, n_zeros, **kwargs)

    monkeypatch.setattr(system_identification, "tfest", spy_tfest)
    reduced.identify(
        "freq",
        n_poles=8,
        n_zeros=5,
        min_frequency=10,
        max_frequency=300,
        max_nfev=50,
    )

    f = fitted["w"] / (2 * np.pi)
    assert_allclose([f.min(), f.max()], [10, 300], atol=0.25)
    assert f.min() >= 10 and f.max() <= 300
    assert fitted["options"] == {"max_nfev": 50}


def test_simulate_closed_loop_reproduces_another_disturbance(freq_identification):
    identification, model, *_ = freq_identification
    t, d = get_prbs_ident_disturbance(
        2e-5, changing_time=0.02, steady_time=0.1, n_steps=10, step_amplitude=1e-5
    )
    y = _closed_loop_displacement(t, d)

    assert_allclose(
        identification.simulate_closed_loop(_known_plant(), t, d),
        y,
        atol=1e-6 * np.max(np.abs(y)),
    )
    y_model = identification.simulate_closed_loop(model, t, d)
    assert 100 * (1 - np.linalg.norm(y - y_model) / np.linalg.norm(y - y.mean())) > 99


def test_simulate_closed_loop_warns_when_unstable():
    weak = SimpleNamespace(get_analog_controller=lambda: ct.tf([0.5], [1.0]))
    t = np.arange(0, 1, 0.01)
    identification = SystemIdentification(None, None, t, bearing=weak)

    with pytest.warns(UserWarning, match="unstable"):
        identification.simulate_closed_loop(ct.tf([1.0], [1.0, -1.0]), t, np.ones(100))


@pytest.mark.parametrize(
    "missing",
    ["n_poles", "n_zeros", "min_frequency", "max_frequency", "d_ref", "bearing"],
)
def test_freq_requires_arguments(missing):
    t = np.arange(100) * 0.01
    data = {"d_ref": np.ones(100), "bearing": _known_bearing()}
    options = {"n_poles": 2, "n_zeros": 0, "min_frequency": 1, "max_frequency": 10}
    data.pop(missing, None)
    options.pop(missing, None)
    identification = SystemIdentification(np.ones(100), np.ones(100), t, **data)

    with pytest.raises(ValueError, match=missing):
        identification.identify("freq", **options)


@pytest.mark.parametrize("method", ["de", "slsqp"])
def test_identify_rejects_removed_methods(method):
    identification = SystemIdentification(np.zeros(3), np.zeros(3), np.arange(3.0))

    with pytest.raises(ValueError, match=f"Unknown method '{method}'"):
        identification.identify(method)


def _closed_loop_current(t, d):
    """Return the bearing current u = -C (y + d) of the closed loop."""
    current = -ct.feedback(_known_bearing().get_analog_controller(), _known_plant())
    return _zoh_response(current, t, d)


@pytest.fixture(scope="module")
def time_identification():
    # The seed makes the PRBS, and therefore the test, reproducible.
    t, d = get_prbs_ident_disturbance(
        1e-4,
        changing_time=0.002,
        steady_time=0.02,
        n_steps=500,
        step_amplitude=10e-6,
        seed=0,
    )
    identification = SystemIdentification(
        _closed_loop_current(t, d),
        _closed_loop_displacement(t, d),
        t,
        d_ref=d,
        bearing=_known_bearing(),
    )
    model, fitness, y_model = identification.identify("time", n_poles=8, n_zeros=5)
    return identification, model, fitness, y_model


def test_time_recovers_known_plant(time_identification):
    identification, model, fitness, y_model = time_identification
    w = 2 * np.pi * np.logspace(0, 3, 300)
    plant_freq = _known_plant()(1j * w)
    model_freq = model(1j * w)

    relative_error = np.linalg.norm(model_freq - plant_freq) / np.linalg.norm(
        plant_freq
    )
    assert relative_error < 0.01

    unstable_poles = [pole for pole in model.poles() if pole.real > 0]
    assert len(unstable_poles) == 1
    assert_allclose(unstable_poles[0].real, 120.0, rtol=0.005)
    assert len(model.poles()) == 8
    assert len(model.zeros()) == 5

    assert fitness > 99
    assert y_model.shape == identification.y_ref.shape


@pytest.mark.parametrize("missing", ["n_poles", "n_zeros", "d_ref", "bearing"])
def test_time_requires_arguments(missing):
    t = np.arange(100) * 0.01
    data = {"d_ref": np.ones(100), "bearing": _known_bearing()}
    options = {"n_poles": 2, "n_zeros": 0}
    data.pop(missing, None)
    options.pop(missing, None)
    identification = SystemIdentification(np.ones(100), np.ones(100), t, **data)

    with pytest.raises(ValueError, match=missing):
        identification.identify("time", **options)


def test_time_forwards_options_and_excitation(monkeypatch):
    t = np.arange(200) * 1e-3
    d = np.sin(2 * np.pi * 5.0 * t)
    calls = {}

    def fake_time_tfest(t_ref, u, y, n_poles, n_zeros, controller, r, **options):
        calls.update(n_poles=n_poles, n_zeros=n_zeros, r=r, options=options)
        return SimpleNamespace(to_tf=lambda: ct.tf([0.0], [1.0, 1.0]), fit_percent=0.0)

    monkeypatch.setattr(system_identification, "time_tfest", fake_time_tfest)
    bearing = _known_bearing()
    identification = SystemIdentification(
        np.zeros(200), np.zeros(200), t, d_ref=d, bearing=bearing
    )
    identification.identify("time", n_poles=2, n_zeros=1, init_method="svf")

    expected_r = _zoh_response(-bearing.get_analog_controller(), t, d)
    assert calls["n_poles"] == 2
    assert calls["n_zeros"] == 1
    assert calls["options"] == {"init_method": "svf"}
    assert_allclose(calls["r"], expected_r, rtol=1e-7, atol=1e-10)


def test_zoh_forced_response_matches_exact_discretization():
    """The identification simulations hold each input sample (exact ZOH, via expm)."""
    from scipy.linalg import expm

    rng = np.random.default_rng(5)
    n, m, p = 4, 2, 2
    A = rng.normal(size=(n, n))
    A -= (np.max(np.linalg.eigvals(A).real) + 1.0) * np.eye(n)
    B = rng.normal(size=(n, m))
    C = rng.normal(size=(p, n))
    D = rng.normal(size=(p, m))
    dt = 1e-3
    t = np.arange(400) * dt
    U = rng.normal(size=(m, t.size))

    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * dt
    M[:n, n:] = B * dt
    E = expm(M)
    Ad, Bd = E[:n, :n], E[:n, n:]
    x = np.zeros(n)
    expected = np.empty((p, t.size))
    for k in range(t.size):
        expected[:, k] = C @ x + D @ U[:, k]
        x = Ad @ x + Bd @ U[:, k]

    actual = system_identification.zoh_forced_response(ct.ss(A, B, C, D), t, U)

    assert actual.shape == (p, t.size)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))


def test_resolve_disturbance_signal_keeps_given_time_vector():
    t = np.arange(50) * 1e-3
    u = np.sin(2 * np.pi * 10.0 * t)

    t_out, u_out, dt = system_identification.resolve_disturbance_signal((t, u))

    assert t_out is t
    assert_equal(u_out, u)
    assert dt == pytest.approx(1e-3, rel=1e-12)


def test_resolve_disturbance_signal_accepts_a_list_pair():
    t = np.arange(10) * 1e-3
    u = np.sin(2 * np.pi * 50.0 * t)
    u[0] = 0.0

    t_out, u_out, dt = system_identification.resolve_disturbance_signal([t, u])

    assert_equal(u_out, u)
    assert dt == pytest.approx(1e-3, rel=1e-12)


def test_resolve_disturbance_signal_builds_time_from_dt():
    u = np.ones(20)
    u[0] = 0.0

    t, u_out, dt = system_identification.resolve_disturbance_signal(u, dt=2e-3)

    assert_allclose(t, np.arange(20) * 2e-3)
    assert_equal(u_out, u)
    assert dt == 2e-3


@pytest.mark.parametrize(
    ("signal", "dt", "message"),
    [
        (np.ones(10), None, "'dt' is required"),
        ((np.arange(10) * 1e-3, np.ones(9)), None, "same length"),
        ((np.arange(10.0) ** 2 * 1e-3, np.ones(10)), None, "uniformly spaced"),
        ((np.arange(10) * 1e-3, np.r_[0.0, np.nan, np.ones(8)]), None, "finite"),
        ((np.array([0.0]), np.array([0.0])), None, "at least 2 samples"),
        ((np.arange(10) * 1e-3, np.ones(10)), 2e-3, "does not match"),
        (np.ones(10), 0.0, "positive, finite"),
        (np.ones(10), -1e-3, "positive, finite"),
        (np.ones((2, 10)), None, "two-row array"),
    ],
)
def test_resolve_disturbance_signal_rejects_invalid_input(signal, dt, message):
    with pytest.raises(ValueError, match=message):
        system_identification.resolve_disturbance_signal(signal, dt=dt)


def test_resolve_disturbance_signal_warns_when_not_starting_near_zero():
    t = np.arange(10) * 1e-3

    with pytest.warns(UserWarning, match="does not start near zero"):
        system_identification.resolve_disturbance_signal((t, np.ones(10)))


def test_estimate_excitation_band_follows_a_pure_tone():
    t = np.arange(4000) * 1e-3
    u = 1.0 + np.sin(2 * np.pi * 50.0 * t)

    f_min, f_max = system_identification.estimate_excitation_band(t, u, -40.0)

    assert f_min <= 50.0 <= f_max
    assert f_max - f_min < 5.0


def test_estimate_excitation_band_threshold_nests():
    t = np.arange(4000) * 1e-3
    u = np.sin(2 * np.pi * 50.0 * t) + 0.05 * np.sin(2 * np.pi * 200.0 * t)

    low_20, high_20 = system_identification.estimate_excitation_band(t, u, -20.0)
    low_40, high_40 = system_identification.estimate_excitation_band(t, u, -40.0)

    assert low_40 <= low_20 <= high_20 <= high_40
    assert high_20 < 100.0
    assert high_40 >= 200.0


def test_estimate_excitation_band_ignores_the_mean():
    t = np.arange(4000) * 1e-3
    u = 5.0 + np.sin(2 * np.pi * 50.0 * t)

    f_min, _ = system_identification.estimate_excitation_band(t, u, -40.0)

    assert f_min > 40.0


def test_estimate_excitation_band_rejects_constant_disturbance():
    t = np.arange(100) * 1e-3

    with pytest.raises(ValueError, match="no frequency content"):
        system_identification.estimate_excitation_band(t, np.ones(100))


def test_resolve_disturbance_signal_shifts_time_vector_to_start_at_zero():
    t = np.arange(10) * 1e-3 + 1.0
    u = np.ones(10)

    t_out, _, dt = system_identification.resolve_disturbance_signal((t, u))

    assert t_out[0] == 0.0
    assert_allclose(t_out, np.arange(10) * 1e-3, atol=1e-12)
    assert dt == pytest.approx(1e-3)
