"""Helpers for the magnetic bearings of a rotor.

This module reads the magnetic bearings of a rotor and provides the helpers of the
active magnetic bearing simulations. It also provides the numerical helpers shared by
the identification: the fit in percent, the balancing of state-space systems, and the
zero-order-hold discretization and simulation.
"""

import numpy as np
from numba import njit
from scipy.linalg import expm, matrix_balance

from ross import MagneticBearingElement


def get_ambs(rotor) -> list:
    """
    Get magnetic bearing elements from a rotor, ordered by node number.

    Parameters
    ----------
    rotor : ross.Rotor
        The rotor model.

    Returns
    -------
    ambs : list
        A list of MagneticBearingElement objects found in the rotor,
        sorted by the node (n) in which they are located.

    Examples
    --------
    >>> import ross as rs
    >>> rotor_amb = rs.rotor_example_amb_complex_controllers()
    >>> ambs = get_ambs(rotor_amb)
    >>> len(ambs)
    2
    """
    ambs = [
        brg for brg in rotor.bearing_elements if isinstance(brg, MagneticBearingElement)
    ]
    return sorted(ambs, key=lambda brg: brg.n)


def has_ambs(rotor):
    """
    Check if the rotor has magnetic bearing elements.

    Parameters
    ----------
    rotor : ross.Rotor
        The rotor model.

    Returns
    -------
    has_ambs : bool
        True if the rotor has magnetic bearing elements, False otherwise.

    Examples
    --------
    >>> import ross as rs
    >>> rotor_amb = rs.rotor_example_amb_complex_controllers()
    >>> has_ambs(rotor_amb)
    True
    """
    ambs = get_ambs(rotor)
    return len(ambs) > 0


def apply_sensitivity_disturbance(
    step, x_dof, v_disp, w_disp, sens_dof, sens_dist, sens_results
):
    """
    Apply a disturbance to the sensor signal for sensitivity analysis.

    Parameters
    ----------
    step : int
        Current simulation step.
    x_dof : int
        DOF index for x-direction.
    v_disp : float
        Displacement in v-direction.
    w_disp : float
        Displacement in w-direction.
    sens_dof : int
        DOF index being disturbed.
    sens_dist : array-like
        Array of disturbances.
    sens_results : dict
        Dictionary to store sensitivity results.

    Returns
    -------
    v_disp, w_disp : float
        Updated displacements.

    Examples
    --------
    >>> sens_results = {"excitation_signal": [], "disturbed_signal": [], "sensor_signal": []}
    >>> v_disp, w_disp = apply_sensitivity_disturbance(
    ...     0, 0, 0.1, 0.2, 0, [0.01], sens_results
    ... )
    >>> v_disp
    0.11
    """
    is_x_dof = sens_dof == x_dof
    sensor_signal = v_disp if is_x_dof else w_disp
    excitation = sens_dist[step]

    if is_x_dof:
        v_disp += excitation
    else:
        w_disp += excitation

    disturbed_signal = v_disp if is_x_dof else w_disp

    sens_results["excitation_signal"].append(excitation)
    sens_results["disturbed_signal"].append(disturbed_signal)
    sens_results["sensor_signal"].append(sensor_signal)

    return v_disp, w_disp


def log_amb_data(
    amb_data,
    step,
    i,
    x_disp,
    y_disp,
    force_v,
    force_w,
    force_x,
    force_y,
    current_v,
    current_w,
):
    """
    Log magnetic bearing data for a given simulation step.

    Parameters
    ----------
    amb_data : dict
        Dictionary to store AMB data.
    step : int
        Current simulation step.
    i : int
        Index of the magnetic bearing.
    x_disp, y_disp : float
        Displacements in x and y directions.
    force_v, force_w : float
        Forces in v and w directions.
    force_x, force_y : float
        Forces in x and y directions.
    current_v, current_w : float
        Currents in v and w directions.

    Returns
    -------
    None

    Examples
    --------
    >>> import numpy as np
    >>> amb_data = {"x_amb": np.zeros((1, 2)), "v_amb": np.zeros((1, 2)),
    ...             "F_x": np.zeros((1, 2)), "F_v": np.zeros((1, 2)),
    ...             "I": np.zeros((1, 2))}
    >>> log_amb_data(amb_data, 1, 0, 0.1, 0.2, 10, 20, 30, 40, 1, 2)
    >>> amb_data["x_amb"][0, 0:2]
    array([0.1, 0.2])
    """
    idx = 2 * i
    step_idx = step - 1

    amb_data["x_amb"][step_idx, idx : idx + 2] = [x_disp, y_disp]
    amb_data["v_amb"][step_idx, idx : idx + 2] = [x_disp, y_disp]
    amb_data["F_x"][step_idx, idx : idx + 2] = [force_x, force_y]
    amb_data["F_v"][step_idx, idx : idx + 2] = [force_v, force_w]
    amb_data["I"][step_idx, idx : idx + 2] = [current_v, current_w]


def print_progress(step, time_step, progress_interval, force_x, force_y, tag):
    """
    Print the simulation progress for magnetic bearing forces.

    Parameters
    ----------
    step : int
        Current simulation step.
    time_step : float
        Time step size.
    progress_interval : float
        Interval for printing progress.
    force_x, force_y : float
        Forces in x and y directions.
    tag : str
        Tag for the bearing or rotor.

    Returns
    -------
    None

    Examples
    --------
    >>> print_progress(10, 0.1, 1.0, 100, 200, "AMB_1")
    Force x / y (N): 100.000000 / 200.000000 (AMB_1)
    """
    time_progress_ratio = (step * time_step) / progress_interval
    if abs(time_progress_ratio - round(time_progress_ratio)) < 1e-9:
        print(f"Force x / y (N): {force_x:.6f} / {force_y:.6f} ({tag})")


def fit_percent(reference, prediction):
    """Return the fit of a prediction to a reference, in percent.

    The fit is ``100 * (1 - norm(reference - prediction) / norm(reference -
    mean(reference)))``, the definition of the MATLAB "Fit to estimation data".
    It is 100 for a perfect prediction and can be negative when the prediction is
    worse than the mean of the reference. Complex values are allowed.

    Parameters
    ----------
    reference : array_like
        Measured values, real or complex.
    prediction : array_like
        Model values at the same points as ``reference``.

    Returns
    -------
    float
        Fit in percent. It is 0.0 when the reference has no variation, because the
        fit is undefined there.

    Examples
    --------
    >>> fit_percent(np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 4.0]))
    100.0
    >>> fit_percent(np.ones(3), np.zeros(3))
    0.0
    """
    reference = np.asarray(reference)
    prediction = np.asarray(prediction)
    deviation = np.linalg.norm(reference - np.mean(reference))
    if deviation == 0:
        return 0.0
    return float(100 * (1 - np.linalg.norm(reference - prediction) / deviation))


def balance_state_space(A, B, C):
    """Return a diagonally balanced realization of a state-space system.

    The balancing is the diagonal similarity ``D^-1 A D`` chosen by
    ``scipy.linalg.matrix_balance``. The input-output map does not change, but the
    spread of the coefficients is reduced, which improves the matrix exponentials
    used by :func:`zoh_discretize`.

    Parameters
    ----------
    A : array_like, shape (n, n)
        State matrix.
    B : array_like, shape (n, m)
        Input matrix.
    C : array_like, shape (p, n)
        Output matrix.

    Returns
    -------
    A_b, B_b, C_b : numpy.ndarray
        Balanced matrices, ``D^-1 A D``, ``D^-1 B`` and ``C D``.
    scale : numpy.ndarray
        Diagonal of ``D``. An initial state ``x0`` becomes ``x0 / scale`` in the
        balanced coordinates.

    Examples
    --------
    >>> A = np.array([[-1.0, 100.0], [0.0, -2.0]])
    >>> B = np.array([[1.0], [1.0]])
    >>> C = np.array([[1.0, 0.0]])
    >>> A_b, B_b, C_b, scale = balance_state_space(A, B, C)
    >>> bool(np.allclose(np.linalg.eigvals(A_b), np.linalg.eigvals(A)))
    True
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)
    _, (scale, _) = matrix_balance(A, permute=False, separate=True)
    A_b = A * scale[None, :] / scale[:, None]
    return A_b, B / scale[:, None], C * scale[None, :], scale


def zoh_discretize(A, B, dt):
    """Return the exact zero-order-hold discretization of a continuous system.

    The discrete model ``x[k+1] = Ad x[k] + Bd u[k]`` takes the input ``u[k]`` as
    constant over the sampling interval ``dt``. ``Ad`` and ``Bd`` are the blocks of
    the exponential of ``[[A dt, B dt], [0, 0]]``.

    Parameters
    ----------
    A : numpy.ndarray, shape (n, n)
        State matrix of the continuous system.
    B : numpy.ndarray, shape (n, m)
        Input matrix of the continuous system.
    dt : float
        Sampling interval, in seconds.

    Returns
    -------
    Ad : numpy.ndarray, shape (n, n)
        Discrete state matrix.
    Bd : numpy.ndarray, shape (n, m)
        Discrete input matrix.

    Examples
    --------
    >>> Ad, Bd = zoh_discretize(np.array([[0.0]]), np.array([[1.0]]), 0.5)
    >>> float(Ad[0, 0]), float(Bd[0, 0])
    (1.0, 0.5)
    """
    n, m = B.shape
    augmented = np.zeros((n + m, n + m))
    augmented[:n, :n] = A * dt
    augmented[:n, n:] = B * dt
    exponential = expm(augmented)
    return exponential[:n, :n], exponential[:n, n:]


@njit
def _zoh_kernel(Ad, Bd, C, D, U, x0):
    """Sample-by-sample simulation of a discrete system, compiled with Numba."""
    n = Ad.shape[0]
    p = C.shape[0]
    m = U.shape[0]
    N = U.shape[1]
    y = np.empty((p, N))
    x = x0.copy()
    x_next = np.empty(n)
    for k in range(N):
        for i in range(p):
            acc = 0.0
            for j in range(n):
                acc += C[i, j] * x[j]
            for j in range(m):
                acc += D[i, j] * U[j, k]
            y[i, k] = acc
        for i in range(n):
            acc = 0.0
            for j in range(n):
                acc += Ad[i, j] * x[j]
            for j in range(m):
                acc += Bd[i, j] * U[j, k]
            x_next[i] = acc
        for i in range(n):
            x[i] = x_next[i]
    return y


def zoh_simulate(Ad, Bd, C, D, U, x0=None):
    """Simulate a discrete system from the state ``x0`` with inputs ``U``.

    The output at sample ``k`` is ``C x[k] + D U[:, k]``, and the state advances with
    ``x[k+1] = Ad x[k] + Bd U[:, k]``. The loop is compiled with Numba.

    Parameters
    ----------
    Ad : numpy.ndarray, shape (n, n)
        Discrete state matrix.
    Bd : numpy.ndarray, shape (n, m)
        Discrete input matrix.
    C : numpy.ndarray, shape (p, n)
        Output matrix.
    D : numpy.ndarray, shape (p, m)
        Feedthrough matrix.
    U : numpy.ndarray, shape (m, N)
        Inputs, one row per input and one column per sample.
    x0 : numpy.ndarray, shape (n,), optional
        Initial state. Default is zero.

    Returns
    -------
    numpy.ndarray, shape (p, N)
        Outputs at every sample.
    """
    Ad = np.ascontiguousarray(Ad, dtype=float)
    Bd = np.ascontiguousarray(Bd, dtype=float)
    C = np.ascontiguousarray(C, dtype=float)
    D = np.ascontiguousarray(D, dtype=float)
    U = np.ascontiguousarray(U, dtype=float)
    if x0 is None:
        x0 = np.zeros(Ad.shape[0])
    x0 = np.ascontiguousarray(x0, dtype=float)
    return _zoh_kernel(Ad, Bd, C, D, U, x0)
