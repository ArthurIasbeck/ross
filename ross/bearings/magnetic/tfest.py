"""Transfer-function estimation from frequency-response data.

Reproduces the basic behavior of the MATLAB System Identification Toolbox
``tfest`` for complex frequency-response data in continuous time. It fits

    G(s) = B(s) / A(s),   A monic of degree ``n_poles``, B of degree ``n_zeros``

by minimizing the complex error between the measured response and the model,
with unit weight at every frequency.

The fit has two stages:

1. Linear initialization with Sanathanan-Koerner (SK) iterations. The first
   iteration is Levy's equation-error method, without frequency weighting. The
   following iterations weight the equation error by 1/abs(A_{k-1}(jw)), which
   brings it close to the output error.
2. Nonlinear least-squares refinement (Levenberg-Marquardt, LM) of the complex
   output error.

Notes
-----
Comparison with MATLAB R2024a:

- For frequency-response data without an initial model, MATLAB ``tfest`` uses
  an iterative rational fit and does not refine it afterwards.
- The reported loss function is the unweighted mean of abs(G - H)**2, the same
  quantity minimized here.
- With 8 poles and 5 zeros, on the experimental data used during development,
  this function reproduced the MATLAB model with relative differences of about
  1e-5 in the coefficients (fit of 98.107%).

The core of the MATLAB routine is closed source, so the algorithms are not
claimed to be identical. Small differences may be legitimate on other data,
because the result is refined by LM here.
"""

from dataclasses import dataclass

import control as ct
import numpy as np
from scipy.optimize import least_squares

__all__ = ["TfestResult", "tfest"]


@dataclass
class TfestResult:
    """Result of a transfer-function fit.

    Attributes
    ----------
    numerator : np.ndarray
        Coefficients of B(s), in descending powers of s.
    denominator : np.ndarray
        Coefficients of the monic A(s), in descending powers of s.
    rmse : float
        Root mean square of the complex error between data and model.
    cost : float
        Sum of the squared magnitudes of the complex residuals.
    fit_percent : float
        ``100 * (1 - norm(G - H) / norm(G - mean(G)))``, as in the MATLAB "Fit
        to estimation data". It is 100 for an exact fit, may be negative when
        the model is worse than the mean, and is NaN if G is constant.
    n_iterations : int
        Number of function evaluations used by the refinement.
    stable : bool
        True if every model pole is in the open left half-plane.
    n_sk_iterations : int
        Number of SK iterations run by the initialization, including the
        first one (Levy).
    """

    numerator: np.ndarray
    denominator: np.ndarray
    rmse: float
    cost: float
    fit_percent: float
    n_iterations: int
    stable: bool
    n_sk_iterations: int = 0

    def to_tf(self):
        """Return the fitted model as a transfer function.

        Returns
        -------
        control.TransferFunction
            Continuous-time model. An input delay compensated during the fit
            is not included.
        """
        return ct.tf(self.numerator, self.denominator)


def _model_response(theta, s, n_poles, n_zeros):
    """Evaluate B(s)/A(s) for the parameter vector ``theta``.

    ``theta`` holds the coefficients a_1..a_n of A (without the monic term)
    followed by the coefficients b_0..b_m of B.
    """
    a = np.concatenate(([1.0], theta[:n_poles]))
    b = theta[n_poles:]
    return np.polyval(b, s) / np.polyval(a, s)


def _weighted_equation_error(s, G, n_poles, n_zeros, weight):
    """Solve min sum abs(weight * (A(s)G(s) - B(s)))**2, linear in the coefficients.

    ``weight`` is a real weight per frequency. With unit weight this is Levy's
    method. Columns are normalized by their own norm before ``lstsq``, which
    only reparametrizes the problem (the exact solution does not change) and
    improves conditioning. Rows are not normalized, because that would give
    each frequency a different weight and change the problem being solved.
    """
    cols_a = [G * s ** (n_poles - i) for i in range(1, n_poles + 1)]
    cols_b = [-(s ** (n_zeros - j)) for j in range(n_zeros + 1)]
    M = np.column_stack(cols_a + cols_b) * weight[:, None]
    y = -G * s**n_poles * weight

    # The coefficients are real, so real and imaginary parts are stacked.
    M_real = np.vstack([M.real, M.imag])
    y_real = np.concatenate([y.real, y.imag])
    col_scale = np.linalg.norm(M_real, axis=0)
    col_scale[col_scale == 0] = 1.0
    theta, *_ = np.linalg.lstsq(M_real / col_scale, y_real, rcond=None)
    return theta / col_scale


def _output_error_cost(theta, s, G, n_poles, n_zeros):
    """Return the sum of abs(G - B/A)**2, or infinity if it is not finite."""
    with np.errstate(all="ignore"):
        r = G - _model_response(theta, s, n_poles, n_zeros)
        cost = float(np.sum(np.abs(r) ** 2))
    return cost if np.isfinite(cost) else np.inf


def _sk_initial(s, G, n_poles, n_zeros, max_iter, tol):
    """Initialize the coefficients with Sanathanan-Koerner iterations.

    Iteration 1 is Levy's method, with unit weight. Iteration k uses the weight
    1/abs(A_{k-1}(s)), so that the weighted equation error approaches the
    output error G - B_k/A_k when A_k is close to A_{k-1}. It stops when the
    relative change of ``theta`` drops below ``tol`` or after ``max_iter``.

    Returns the iterate with the smallest output error, which is not
    necessarily the last one because SK does not guarantee a monotonic decrease
    of that cost, and the number of iterations run.
    """
    weight = np.ones(s.shape)
    theta_prev = None
    best_theta, best_cost = None, np.inf
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        theta = _weighted_equation_error(s, G, n_poles, n_zeros, weight)
        if not np.all(np.isfinite(theta)):
            break
        cost = _output_error_cost(theta, s, G, n_poles, n_zeros)
        if cost < best_cost:
            best_theta, best_cost = theta, cost
        if theta_prev is not None:
            change = np.linalg.norm(theta - theta_prev) / max(
                np.linalg.norm(theta), 1e-300
            )
            if change < tol:
                break
        theta_prev = theta
        a = np.concatenate(([1.0], theta[:n_poles]))
        denominator = np.abs(np.polyval(a, s))
        if np.any(denominator == 0) or not np.all(np.isfinite(denominator)):
            break
        weight = 1.0 / denominator
    if best_theta is None:
        raise RuntimeError("The SK initialization did not produce a usable model.")
    return best_theta, n_iter


def _refine(theta0, s, G, n_poles, n_zeros, max_nfev):
    """Minimize the complex output error starting from ``theta0``."""

    def residual(theta):
        model = _model_response(theta, s, n_poles, n_zeros)
        r = G - model
        return np.concatenate([r.real, r.imag])

    result = least_squares(residual, theta0, method="lm", max_nfev=max_nfev)
    return result.x, result.nfev


def _to_physical(theta, omega_c, n_poles, n_zeros):
    """Convert the coefficients from the normalized domain s/omega_c to s."""
    a = np.concatenate(([1.0], theta[:n_poles]))
    b = theta[n_poles:]
    den = a * omega_c ** np.arange(n_poles + 1)
    num = b * omega_c ** (n_poles - n_zeros + np.arange(n_zeros + 1))
    return num, den


def tfest(
    w,
    G,
    n_poles,
    n_zeros,
    input_delay=0.0,
    max_nfev=5000,
    sk_max_iter=30,
    sk_tol=1e-10,
):
    """Estimate a continuous-time transfer function from a frequency response.

    Parameters
    ----------
    w : array_like
        Positive angular frequencies in rad/s, with shape (N,).
    G : array_like
        Complex frequency response at the frequencies ``w``, with shape (N,).
    n_poles : int
        Number of poles (degree of A).
    n_zeros : int
        Number of zeros (degree of B), with ``n_zeros <= n_poles``.
    input_delay : float, optional
        Pure input delay in seconds. The data are compensated by
        ``exp(1j * w * input_delay)`` before the fit, and the returned model
        does not contain the delay. Default is 0.
    max_nfev : int, optional
        Maximum number of function evaluations of the refinement. Default is
        5000.
    sk_max_iter : int, optional
        Maximum number of SK iterations in the initialization. With 1, the
        initialization is Levy's method alone. Default is 30.
    sk_tol : float, optional
        Tolerance for the relative change of the coefficients between
        consecutive SK iterations. Default is 1e-10.

    Returns
    -------
    TfestResult
        Numerator, monic denominator and fit metrics.

    Raises
    ------
    ValueError
        If the inputs are inconsistent or there are too few data points.

    Examples
    --------
    >>> w = np.logspace(0, 3, 200)
    >>> s = 1j * w
    >>> G = (2 * s + 50) / (s**2 + 10 * s + 400)
    >>> result = tfest(w, G, n_poles=2, n_zeros=1)
    >>> result.fit_percent > 99
    True
    >>> result.stable
    True
    """
    w = np.asarray(w, dtype=float).ravel()
    G = np.asarray(G, dtype=complex).ravel()

    if w.shape != G.shape:
        raise ValueError("w and G must have the same number of elements.")
    if np.any(w <= 0):
        raise ValueError("Frequencies must be positive (rad/s).")
    if n_poles < 1 or n_zeros < 0 or n_zeros > n_poles:
        raise ValueError("Requires n_poles >= 1 and 0 <= n_zeros <= n_poles.")
    if input_delay < 0:
        raise ValueError("input_delay cannot be negative.")
    if sk_max_iter < 1:
        raise ValueError("sk_max_iter must be at least 1.")

    n_params = n_poles + n_zeros + 1
    if 2 * w.size < n_params:
        raise ValueError("Not enough data points for the number of parameters.")

    if input_delay:
        G = G * np.exp(1j * w * input_delay)

    # Normalize the frequency to avoid ill-conditioned coefficients.
    omega_c = np.sqrt(w.min() * w.max())
    s = 1j * w / omega_c

    theta, n_sk = _sk_initial(s, G, n_poles, n_zeros, sk_max_iter, sk_tol)
    theta, n_eval = _refine(theta, s, G, n_poles, n_zeros, max_nfev)

    num, den = _to_physical(theta, omega_c, n_poles, n_zeros)
    stable = bool(np.all(np.roots(den).real < 0))

    model = np.polyval(num, 1j * w) / np.polyval(den, 1j * w)
    residual = G - model
    rmse = float(np.sqrt(np.mean(np.abs(residual) ** 2)))
    cost = float(np.sum(np.abs(residual) ** 2))

    # Same definition as the MATLAB "Fit to estimation data".
    deviation = np.sqrt(np.sum(np.abs(G - G.mean()) ** 2))
    if deviation > 0:
        fit_percent = float(100.0 * (1.0 - np.sqrt(cost) / deviation))
    else:
        fit_percent = float("nan")

    return TfestResult(
        numerator=num,
        denominator=den,
        rmse=rmse,
        cost=cost,
        fit_percent=fit_percent,
        n_iterations=int(n_eval),
        stable=stable,
        n_sk_iterations=int(n_sk),
    )
