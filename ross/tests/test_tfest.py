import control as ct
import numpy as np
import pytest
from numpy.testing import assert_allclose

from ross.bearings.magnetic.tfest import TfestResult, tfest


def _response(num, den, w):
    return np.polyval(num, 1j * w) / np.polyval(den, 1j * w)


def test_tfest_recovers_known_system():
    w = np.logspace(0, 4, 400)
    poles = np.array([-5 + 300j, -5 - 300j, -40, -900])
    num = 1e-3 * np.poly([-20, -500])
    den = np.poly(poles)

    result = tfest(w, _response(num, den, w), n_poles=4, n_zeros=2)

    assert isinstance(result, TfestResult)
    assert result.fit_percent > 99.999
    assert result.stable
    assert_allclose(
        np.sort_complex(np.roots(result.denominator)),
        np.sort_complex(poles),
        rtol=1e-6,
    )
    assert_allclose(result.numerator, num, rtol=1e-6)


def test_tfest_recovers_unstable_pole():
    w = np.logspace(0, 3, 300)
    num = np.array([2.0, 30.0])
    den = np.poly([50.0, -70.0, -400.0])

    result = tfest(w, _response(num, den, w), n_poles=3, n_zeros=1)

    assert not result.stable
    assert_allclose(np.max(np.roots(result.denominator).real), 50.0, rtol=1e-6)


def test_tfest_compensates_input_delay():
    w = np.logspace(0, 3, 300)
    num, den = np.array([100.0]), np.array([1.0, 100.0])
    delay = 1e-3
    response = _response(num, den, w) * np.exp(-1j * w * delay)

    result = tfest(w, response, n_poles=1, n_zeros=0, input_delay=delay)

    assert_allclose(result.denominator, den, rtol=1e-6)
    assert_allclose(result.numerator, num, rtol=1e-6)


def test_tfest_result_to_tf():
    w = np.logspace(0, 3, 100)
    result = tfest(w, _response([100.0], [1.0, 100.0], w), n_poles=1, n_zeros=0)

    model = result.to_tf()

    assert isinstance(model, ct.TransferFunction)
    assert_allclose(model.num[0][0], result.numerator)
    assert_allclose(model.den[0][0], result.denominator)


@pytest.mark.parametrize(
    "w, n_response, options, message",
    [
        ([0.0, 1.0, 2.0], 3, {}, "positive"),
        ([-1.0, 1.0, 2.0], 3, {}, "positive"),
        ([1.0, 2.0, 3.0], 2, {}, "same number"),
        ([1.0, 2.0, 3.0], 3, {"n_zeros": 2}, "n_zeros <= n_poles"),
        ([1.0, 2.0, 3.0], 3, {"n_poles": 0, "n_zeros": 0}, "n_poles >= 1"),
        ([1.0, 2.0, 3.0], 3, {"input_delay": -1.0}, "input_delay"),
        ([1.0, 2.0, 3.0], 3, {"sk_max_iter": 0}, "sk_max_iter"),
        ([1.0, 2.0, 3.0], 3, {"n_poles": 8, "n_zeros": 5}, "Not enough"),
    ],
)
def test_tfest_rejects_invalid_input(w, n_response, options, message):
    options = {"n_poles": 1, "n_zeros": 0, **options}

    with pytest.raises(ValueError, match=message):
        tfest(w, np.ones(n_response, dtype=complex), **options)
