"""Transfer-function estimation from closed-loop time-domain data.

Follows the structure of the MATLAB ``tfest`` for ``iddata`` objects, restricted to
closed-loop data. The magnetic bearing plant is unstable in open loop, so there is
no open-loop mode: the controller ``C`` (negative feedback, ``u = r - C y``) and the
excitation ``r`` injected into the loop are required.

(1) Initialization by linear methods, without a user guess: SVF and CLSRIVC (the
closed-loop version of SRIVC, by Gilson, Garnier, Young and Van den Hof). (2)
Nonlinear refinement of the closed-loop output error (CLOE), with the prediction
``y = G/(1+GC) r``. This module does not claim to follow the internal MATLAB
algorithm.

The simulations of the candidate models use a balanced state-space realization,
discretized exactly (``expm`` of augmented matrices) under the input hold selected by
``hold``, and simulated sample by sample. ``ct.forced_response`` and ``ct.c2d`` are not
used in the cost functions. The filtered-derivative filters (SVF and IV prefilters) use
a controllable realization whose states are the filtered derivatives, simulated in the
same way. The sample-by-sample loops (``_sim_loop`` and ``_filter_loop``) are compiled
with Numba (``njit``). Balancing and discretization remain in SciPy.

The IV prefilter is ``1/A_s(p)``, where ``A_s`` is ``A`` with the right-half-plane
roots reflected. Only the prefilter is mirrored: the closed loop uses the original
denominator. The mirroring preserves the magnitude of ``1/A(p)`` and makes the filter
stable, which is required to simulate it over the record.

The normalized data use the frequency ``p = s / omega_c`` and amplitudes divided by
the standard deviation of ``u`` and ``y``. This avoids the ill-conditioning of the
coefficients.
"""

from dataclasses import dataclass

import control as ct
import numpy as np
import scipy.linalg as sla
from numba import njit
from scipy.optimize import least_squares

__all__ = ["TimeTfestResult", "time_tfest"]


def _init_hint(hold):
    """Return what to try when the initialization fails, for the given ``hold``."""
    hint = (
        "Try a lower n_poles, a faster excitation (shorter PRBS transition and "
        "plateau), or a smaller sampling interval"
    )
    if hold == "zoh":
        hint += ", or hold='foh' if the input is linear between samples"
    return hint + "."


@dataclass
class TimeTfestResult:
    """Result of the time-domain fit.

    Attributes
    ----------
    numerator : np.ndarray
        Coefficients of B(s), in descending powers, in physical units, with length
        ``n_poles + 1``.
    denominator : np.ndarray
        Coefficients of the monic A(s), in descending powers, in physical units (s
        in rad/s).
    fit_percent : float
        ``100 * (1 - norm(y - y_hat) / norm(y - mean(y)))``, over the final simulated
        output.
    cost : float
        Sum of squared residuals on the original scale of ``y``.
    stable : bool
        True if all poles of A are in the open left half-plane.
    init_method : str
        Initialization chosen: ``"svf"`` or ``"iv"``.
    init_fit_percent : dict
        Fit of each evaluated initialization.
    n_iv_iterations : int
        Number of accepted IV iterations.
    n_nfev : int
        Number of function evaluations of the refinement.
    closed_loop_stable : bool
        True if the closed loop with the final model is stable.
    """

    numerator: np.ndarray
    denominator: np.ndarray
    fit_percent: float
    cost: float
    stable: bool
    init_method: str
    init_fit_percent: dict
    n_iv_iterations: int
    n_nfev: int
    closed_loop_stable: bool

    def to_tf(self):
        """Return the fitted model as a transfer function.

        Returns
        -------
        control.TransferFunction
            Continuous-time model in physical units.
        """
        return ct.tf(self.numerator, self.denominator)


def _split(theta, n_poles):
    """Split θ = [a_{n-1}..a_0, b_m..b_0] into the monic A (descending) and B."""
    a = np.concatenate(([1.0], theta[:n_poles]))
    b = theta[n_poles:]
    return a, b


def _tf_to_ss(num, den):
    """Controllable canonical form of num(p)/den(p), monic den, descending powers.

    Returns (A, B, C, d), with d the direct term as a 1x1 matrix.
    """
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    n = den.size - 1
    num = np.concatenate([np.zeros(n + 1 - num.size), num])
    d = num[0]
    num = num - d * den
    A = np.zeros((n, n))
    A[0, :] = -den[1:]
    A[1:, :-1] = np.eye(n - 1)
    B = np.zeros((n, 1))
    B[0, 0] = 1.0
    C = num[1:][None, :]
    return A, B, C, np.array([[d]])


def _plant_ss(theta, n_poles):
    """Normalized realization of Ĝ(p) = B(p)/A(p) from θ."""
    a, b = _split(theta, n_poles)
    return _tf_to_ss(b, a)


def _closed_loop(Ap, Bp, Cp, Dp, Ac, Bc, Cc, Dc):
    """Loop r -> (y, u) with u = r - C y. States z = [x_plant; x_controller].

    Dp and Dc are scalars. Returns (A_cl, B_cl, C_out, D_out), with C_out = [C_y; C_u]
    and D_out = [D_y, D_u].
    """
    npl, nc = Ap.shape[0], Ac.shape[0]
    kappa = 1.0 / (1.0 + Dp * Dc)
    Yz = kappa * np.hstack([Cp, -Dp * Cc])
    Yr = kappa * Dp
    Uz = np.hstack([-Dc * kappa * Cp, -Cc + Dc * kappa * Dp * Cc])
    Ur = 1.0 - Dc * Yr
    A_cl = np.block([[Ap, np.zeros((npl, nc))], [np.zeros((nc, npl)), Ac]])
    A_cl = (
        A_cl
        + np.vstack([Bp, np.zeros((nc, 1))]) @ Uz
        + np.vstack([np.zeros((npl, 1)), Bc]) @ Yz
    )
    B_cl = np.vstack([Bp * Ur, Bc * Yr])
    C_out = np.vstack([Yz, Uz])
    D_out = np.array([float(Yr), float(Ur)])
    return A_cl, B_cl, C_out, D_out


def _plant_closed(theta, n_poles, ctrl):
    """Normalized closed loop of Ĝ(θ) with the normalized controller ``ctrl``."""
    Ap, Bp, Cp, Dp = _plant_ss(theta, n_poles)
    Ac, Bc, Cc, Dc = ctrl
    return _closed_loop(Ap, Bp, Cp, float(Dp[0, 0]), Ac, Bc, Cc, float(Dc[0, 0]))


def _is_stable(A):
    """True if all eigenvalues of A are in the open left half-plane."""
    return bool(np.all(np.linalg.eigvals(A).real < 0))


def _balance(A):
    """Diagonal equalization scale (similarity). Returns the vector of scales."""
    _, (scale, _) = sla.matrix_balance(A, permute=False, separate=True)
    return scale


def _zoh(A, B, Ts):
    """Exact ZOH discretization through the exponential of the augmented matrix."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = sla.expm(M * Ts)
    return E[:n, :n], E[:n, n:]


def _discretize(A, B, Ts, hold):
    """Discretize (A, B) under the input hold, with the first-order-hold correction.

    With ``hold="zoh"`` the input is constant over each sample. With ``hold="foh"`` it is
    linear between samples. The FOH state is z_k = x_k - Gamma1 u_k, so that
    z_{k+1} = Ad z_k + Bd u_k, with Bd = Gamma0 + Ad Gamma1, and the output gains the
    direct term C Gamma1. Returns (Ad, Bd, Gamma1), with Gamma1 zero for ZOH. The
    matrices are SISO in the input: Bd has shape (n, 1) and Gamma1 has shape (n,).
    """
    n = A.shape[0]
    if hold == "zoh":
        Ad, Bd = _zoh(A, B, Ts)
        return Ad, Bd, np.zeros(n)
    M = np.zeros((n + 2, n + 2))
    M[:n, :n] = A * Ts
    M[:n, n : n + 1] = B * Ts
    M[n, n + 1] = 1.0
    E = sla.expm(M)
    Ad = E[:n, :n]
    Gamma1 = E[:n, n + 1]
    Gamma0 = E[:n, n] - Gamma1
    Bd = (Gamma0 + Ad @ Gamma1)[:, None]
    return Ad, Bd, Gamma1


@njit
def _sim_loop(Ad, bd, Cb, dv, u, x0):
    """Sample-by-sample loop of the discrete model, compiled with Numba.

    For each k: y_k = Cb x_k + dv u_k and x_{k+1} = Ad x_k + bd u_k, from the initial
    state x0. The new state goes to a separate buffer, so the whole x_k enters both y_k
    and x_{k+1}. Returns an array (q, N).
    """
    n = Ad.shape[0]
    q = Cb.shape[0]
    N = u.shape[0]
    out = np.empty((q, N))
    x = np.empty(n)
    x_next = np.empty(n)
    for i in range(n):
        x[i] = x0[i]
    for k in range(N):
        uk = u[k]
        for i in range(q):
            acc = dv[i] * uk
            for j in range(n):
                acc += Cb[i, j] * x[j]
            out[i, k] = acc
        for i in range(n):
            acc = bd[i] * uk
            for j in range(n):
                acc += Ad[i, j] * x[j]
            x_next[i] = acc
        for i in range(n):
            x[i] = x_next[i]
    return out


@njit
def _filter_loop(Ad, bd, Cmat, dvec, U, x0):
    """Filtered-derivative loop, compiled with Numba.

    For each instant t: y_t = Cmat x_t + dvec U_t and x_{t+1} = Ad x_t + bd U_t, from the
    initial state x0, where U_t is the vector of signals at instant t. Returns an array
    (N, K, c).
    """
    n = Ad.shape[0]
    K = Cmat.shape[0]
    N = U.shape[0]
    c = U.shape[1]
    out = np.empty((N, K, c))
    x = np.empty((n, c))
    x_next = np.empty((n, c))
    for i in range(n):
        for j in range(c):
            x[i, j] = x0[i, j]
    for t in range(N):
        for k in range(K):
            for j in range(c):
                acc = dvec[k] * U[t, j]
                for i in range(n):
                    acc += Cmat[k, i] * x[i, j]
                out[t, k, j] = acc
        for i in range(n):
            for j in range(c):
                acc = bd[i] * U[t, j]
                for p in range(n):
                    acc += Ad[i, p] * x[p, j]
                x_next[i, j] = acc
        for i in range(n):
            for j in range(c):
                x[i, j] = x_next[i, j]
    return out


def _simulate(A, B, C, D, Ts, u, hold):
    """Response of (A, B, C, D) to the sampled input ``u``, from zero state x_0 = 0.

    The realization is balanced by a diagonal scale (similarity) before the
    discretization in ``_discretize``. The sample-by-sample loop is ``_sim_loop``,
    compiled with Numba. Returns an array (q, N), with q output rows.
    """
    scale = _balance(A)
    Ab = A * scale[None, :] / scale[:, None]
    Bb = B / scale[:, None]
    Cb = C * scale[None, :]
    Ad, Bd, gamma1 = _discretize(Ab, Bb, Ts, hold)
    bd = Bd[:, 0]
    dv = np.ravel(D).astype(float) + Cb @ gamma1
    u = np.asarray(u, dtype=float)
    x0 = -gamma1 * u[0]
    return _sim_loop(
        np.ascontiguousarray(Ad),
        np.ascontiguousarray(bd),
        np.ascontiguousarray(Cb),
        np.ascontiguousarray(dv),
        np.ascontiguousarray(u),
        np.ascontiguousarray(x0),
    )


def _filter_bank(den, signals, Ts, hold):
    """Filtered derivatives p^k/den(p) of each signal, for k = 0..n.

    A single controllable realization of 1/den(p) is used, whose states are the
    filtered derivatives. The signals (columns of ``signals``) are simulated together,
    sample by sample, under the input hold ``hold`` at ``Ts``, from zero state. The
    loop is ``_filter_loop``, compiled with Numba. Returns an array (n+1, c, N).
    """
    den = np.asarray(den, dtype=float)
    n = den.size - 1
    A, B, _, _ = _tf_to_ss(np.array([1.0]), den)
    scale = _balance(A)
    Ab = A * scale[None, :] / scale[:, None]
    Bb = B / scale[:, None]
    Cs, ds = [], []
    for k in range(n + 1):
        num = np.zeros(k + 1)
        num[0] = 1.0
        _, _, Ck, dk = _tf_to_ss(num, den)
        Cs.append(Ck[0] * scale)
        ds.append(dk[0, 0])
    Cmat = np.array(Cs)
    Ad, Bd, gamma1 = _discretize(Ab, Bb, Ts, hold)
    dvec = np.array(ds) + Cmat @ gamma1
    U = np.asarray(signals, dtype=float)
    x0 = -np.outer(gamma1, U[0])
    out = _filter_loop(
        np.ascontiguousarray(Ad),
        np.ascontiguousarray(Bd[:, 0]),
        np.ascontiguousarray(Cmat),
        np.ascontiguousarray(dvec),
        np.ascontiguousarray(U),
        np.ascontiguousarray(x0),
    )
    return out.transpose(1, 2, 0)


def _solve_ls(A, b):
    """Least squares with normalized columns (only reparametrizes the problem)."""
    scale = np.linalg.norm(A, axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    x, *_ = np.linalg.lstsq(A / scale, b, rcond=None)
    return x / scale


def _svf_init(y_n, u_n, n_poles, n_zeros, Ts_n, hold):
    """SVF initialization: equation error filtered by (p+1)^(-n), solved by LS.

    The filter transient is not discarded: data and filters start from rest (zero
    states), so the filtered equation holds from the first sample.
    """
    bank = _filter_bank(
        np.poly(-np.ones(n_poles)), np.column_stack([y_n, u_n]), Ts_n, hold
    )
    phi = np.column_stack(
        [-bank[k, 0] for k in range(n_poles)] + [bank[k, 1] for k in range(n_zeros + 1)]
    )
    target = bank[n_poles, 0]
    vartheta = _solve_ls(phi, target)
    a = vartheta[:n_poles]
    b = vartheta[n_poles:]
    return np.concatenate([a[::-1], b[::-1]])


def _mirror_poly(den):
    """Monic polynomial with the right-half-plane roots mirrored (Re -> -Re)."""
    r = np.roots(den)
    r = np.where(r.real > 0, -np.conj(r), r)
    return np.real(np.poly(r))


def _iv_valid(theta, n_poles, ctrl):
    """Accepted IV candidate: finite, with a stable closed loop."""
    if not np.all(np.isfinite(theta)):
        return False
    A_cl = _plant_closed(theta, n_poles, ctrl)[0]
    return bool(np.all(np.isfinite(A_cl)) and _is_stable(A_cl))


def _iv_refine(
    theta0, y_n, u_n, r_n, n_poles, n_zeros, ctrl, Ts_n, max_iter, tol, hold
):
    """CLSRIVC refinement from θ0.

    A new θ is accepted only after checking that it is finite and that the closed loop
    is stable. Returns (θ_valid, number of accepted iterations). If θ0 is not valid,
    returns (None, 0). If θ0 is valid, returns at least θ0, with 0 iterations when no
    iteration is accepted. If an iteration produces an invalid θ, it stops and keeps
    the last valid iteration.
    """
    theta_valid = None
    if _iv_valid(theta0, n_poles, ctrl):
        theta_valid = np.asarray(theta0, dtype=float).copy()
    n_it = 0
    for _ in range(max_iter):
        if theta_valid is None:
            break
        theta = theta_valid
        a, _ = _split(theta, n_poles)
        a_s = _mirror_poly(a)
        A_cl, B_cl, C_out, D_out = _plant_closed(theta, n_poles, ctrl)
        sig = _simulate(A_cl, B_cl, C_out, D_out, Ts_n, r_n, hold)
        x_hat, u_hat = sig[0], sig[1]
        bank = _filter_bank(a_s, np.column_stack([y_n, u_n, x_hat, u_hat]), Ts_n, hold)
        phi = np.column_stack(
            [-bank[k, 0] for k in range(n_poles)]
            + [bank[k, 1] for k in range(n_zeros + 1)]
        )
        zeta = np.column_stack(
            [-bank[k, 2] for k in range(n_poles)]
            + [bank[k, 3] for k in range(n_zeros + 1)]
        )
        target = bank[n_poles, 0]
        vartheta = _solve_ls(zeta.T @ phi, zeta.T @ target)
        new_theta = np.concatenate([vartheta[:n_poles][::-1], vartheta[n_poles:][::-1]])
        if not _iv_valid(new_theta, n_poles, ctrl):
            break
        n_it += 1
        change = np.linalg.norm(new_theta - theta) / max(
            np.linalg.norm(new_theta), 1e-300
        )
        theta_valid = new_theta
        if change < tol:
            break
    return theta_valid, n_it


def _predict(theta, n_poles, r_n, ctrl, Ts_n, hold):
    """Simulated output (normalized) in closed loop, or None if the closed loop is unstable."""
    A_cl, B_cl, C_out, D_out = _plant_closed(theta, n_poles, ctrl)
    if not _is_stable(A_cl):
        return None
    return _simulate(A_cl, B_cl, C_out[:1], D_out[:1], Ts_n, r_n, hold)[0]


def _to_physical(theta, n_poles, n_zeros, omega_c, gain):
    """Convert θ (variable p = s/omega_c, normalized output) to the physical B(s)/A(s)."""
    a, b = _split(theta, n_poles)
    b_full = np.concatenate([np.zeros(n_poles + 1 - b.size), b])
    i = np.arange(n_poles + 1)
    den = a * omega_c**i
    num = gain * b_full * omega_c**i
    return num, den


def _fit_percent(y_n, y_hat):
    """MATLAB fit: 100 * (1 - norm(y - y_hat) / norm(y - mean(y)))."""
    dev = np.linalg.norm(y_n - y_n.mean())
    return float(100.0 * (1.0 - np.linalg.norm(y_n - y_hat) / dev))


def time_tfest(
    t,
    u,
    y,
    n_poles,
    n_zeros,
    controller,
    r,
    init_method="all",
    iv_max_iter=20,
    iv_tol=1e-8,
    max_nfev=2000,
    omega_c=None,
    hold="zoh",
):
    """Estimate a continuous-time transfer function from closed-loop time data.

    Parameters
    ----------
    t : array_like
        Uniformly spaced sampling instants, with shape (N,).
    u : array_like
        Measured plant input (current), with shape (N,).
    y : array_like
        Measured output (displacement with noise), with shape (N,).
    n_poles : int
        Number of plant poles (degree of A), at least 1.
    n_zeros : int
        Number of plant zeros (degree of B), with ``0 <= n_zeros <= n_poles``.
    controller : control.TransferFunction or control.StateSpace
        Controller with negative feedback, ``u = r - C y``. Required.
    r : array_like
        Excitation injected into the loop, with shape (N,). Required.
    init_method : {"svf", "iv", "all"}, optional
        Initialization. ``"all"`` chooses the one with the lowest CLOE cost. Default
        is ``"all"``.
    iv_max_iter : int, optional
        Maximum number of IV iterations. Default is 20.
    iv_tol : float, optional
        Tolerance for the relative change of θ between IV iterations. Default is
        1e-8.
    max_nfev : int, optional
        Maximum number of function evaluations of the refinement. Default is 2000.
    omega_c : float, optional
        Normalization frequency in rad/s. If None, the geometric mean of
        ``2*pi/T_total`` and ``pi/Ts`` is used.
    hold : {"zoh", "foh"}, optional
        Assumed behavior of the input between samples. ``"zoh"`` holds each sample
        constant, as in the original algorithm. ``"foh"`` interpolates linearly, which
        is how ``lsim`` and ``forced_response`` treat the input, so data simulated that
        way need ``"foh"``. Default is ``"zoh"``.

    Returns
    -------
    TimeTfestResult
        Physical numerator and denominator, and the fit metrics. No user initial guess
        is accepted.

    Raises
    ------
    ValueError
        If the inputs are inconsistent.
    RuntimeError
        If no initialization gives a valid model. The message lists what to try.

    Examples
    --------
    A first-order plant G(s) = 50/(s + 20) with a proportional controller C = 2. The
    data are simulated by ``control.forced_response``, which interpolates the input
    linearly, so ``hold="foh"`` is used. The closed loop is 50/(s + 120), and the
    estimate recovers the plant pole.

    >>> t = np.linspace(0.0, 1.0, 1001)
    >>> r = np.sin(2 * np.pi * 3.0 * t) + 0.5 * np.sin(2 * np.pi * 11.0 * t)
    >>> C = ct.tf([2.0], [1.0])
    >>> y = ct.forced_response(ct.feedback(ct.tf([50.0], [1.0, 20.0]), C), t, r).outputs
    >>> u = r - 2.0 * y
    >>> result = time_tfest(t, u, y, n_poles=1, n_zeros=0, controller=C, r=r, hold="foh")
    >>> np.round(result.denominator, 3)
    array([ 1., 20.])
    >>> result.fit_percent > 99.9
    True
    """
    if controller is None or r is None:
        raise ValueError(
            "controller and r are required: the data are always closed-loop."
        )
    t = np.asarray(t, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    r = np.asarray(r, dtype=float).ravel()
    N = t.size
    if not (
        np.all(np.isfinite(t)) and np.all(np.isfinite(u)) and np.all(np.isfinite(y))
    ):
        raise ValueError("t, u and y must contain only finite values.")
    if u.size != N or y.size != N:
        raise ValueError("t, u and y must have the same number of elements.")
    if N < 3:
        raise ValueError("At least 3 samples are required.")
    Ts = t[1] - t[0]
    if Ts <= 0 or not np.allclose(np.diff(t), Ts, rtol=1e-6, atol=0):
        raise ValueError("t must be uniformly sampled (relative tolerance 1e-6).")
    if n_poles < 1:
        raise ValueError("n_poles must be at least 1.")
    if not 0 <= n_zeros <= n_poles:
        raise ValueError("Requires 0 <= n_zeros <= n_poles.")
    if init_method not in ("svf", "iv", "all"):
        raise ValueError("init_method must be 'svf', 'iv' or 'all'.")
    if hold not in ("zoh", "foh"):
        raise ValueError("hold must be 'zoh' or 'foh'.")
    if r.size != N:
        raise ValueError("r must have the same number of elements as t.")
    if not np.all(np.isfinite(r)):
        raise ValueError("r must contain only finite values.")

    sigma_u = np.std(u)
    sigma_y = np.std(y)
    if sigma_u == 0 or sigma_y == 0:
        raise ValueError("u and y must not be constant.")
    if omega_c is None:
        omega_c = np.sqrt((2 * np.pi / (N * Ts)) * (np.pi / Ts))
    Ts_n = Ts * omega_c
    gain = sigma_y / sigma_u
    u_n = u / sigma_u
    y_n = y / sigma_y
    r_n = r / sigma_u

    ss_c = ct.ss(controller)
    ctrl = (ss_c.A / omega_c, ss_c.B / omega_c, gain * ss_c.C, gain * ss_c.D)

    n, m = n_poles, n_zeros
    theta_svf = _svf_init(y_n, u_n, n, m, Ts_n, hold)
    cands = {"svf": theta_svf}
    n_iv = 0
    if init_method in ("iv", "all"):
        theta_iv, n_iv = _iv_refine(
            theta_svf, y_n, u_n, r_n, n, m, ctrl, Ts_n, iv_max_iter, iv_tol, hold
        )
        if theta_iv is not None:
            cands["iv"] = theta_iv
        elif init_method == "iv":
            raise RuntimeError(
                "No valid IV candidate: the SVF initial theta is unstable in closed loop "
                f"or not finite. {_init_hint(hold)}"
            )

    def predict(theta):
        return _predict(theta, n, r_n, ctrl, Ts_n, hold)

    init_fit, init_cost = {}, {}
    for name, th in cands.items():
        pred = predict(th)
        if pred is None or not np.all(np.isfinite(pred)):
            init_cost[name] = np.inf
            init_fit[name] = float("nan")
        else:
            init_cost[name] = float(np.sum((y_n - pred) ** 2))
            init_fit[name] = _fit_percent(y_n, pred)

    if init_method == "all":
        chosen = min(cands, key=lambda k: init_cost[k])
    else:
        chosen = init_method
    if not np.isfinite(init_cost[chosen]):
        raise RuntimeError(
            "No initialization produced a model with a finite simulation. "
            + _init_hint(hold)
        )

    def residual(theta):
        pred = predict(theta)
        if pred is None or not np.all(np.isfinite(pred)):
            return 10.0 * y_n
        return pred - y_n

    result = least_squares(
        residual, cands[chosen], method="trf", x_scale="jac", max_nfev=max_nfev
    )
    theta = result.x

    num, den = _to_physical(theta, n, m, omega_c, gain)
    stable = bool(np.all(np.roots(den).real < 0))
    pred = predict(theta)
    if pred is None:
        y_hat = np.full(N, np.nan)
        fit = float("nan")
        cost = float("nan")
    else:
        y_hat = pred
        fit = _fit_percent(y_n, y_hat)
        cost = float(sigma_y**2 * np.sum((y_n - y_hat) ** 2))
    A_cl, _, _, _ = _plant_closed(theta, n, ctrl)
    closed_loop_stable = _is_stable(A_cl)

    return TimeTfestResult(
        numerator=num,
        denominator=den,
        fit_percent=fit,
        cost=cost,
        stable=stable,
        init_method=chosen,
        init_fit_percent=init_fit,
        n_iv_iterations=n_iv,
        n_nfev=int(result.nfev),
        closed_loop_stable=closed_loop_stable,
    )
