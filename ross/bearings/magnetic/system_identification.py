import time
from warnings import warn

import control as ct
import numpy as np
from scipy.linalg import expm, matrix_balance
from scipy.signal import chirp

from ross.bearings.magnetic.tfest import tfest
from ross.bearings.magnetic.time_tfest import time_tfest
from ross.utils import compute_freq_resp


def _make_rng(seed):
    """Return the random generator of a seed.

    Parameters
    ----------
    seed : int, None or numpy.random.Generator
        A ``Generator`` is returned unchanged, so that one generator can feed
        several disturbances in sequence. An integer gives a reproducible
        generator. ``None`` draws fresh entropy, so results are not reproducible.

    Returns
    -------
    numpy.random.Generator
        Random generator.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def get_prbs_ident_disturbance(
    dt,
    changing_time=0.5,
    steady_time=2.0,
    n_steps=30,
    step_amplitude=50.0,
    seed=0,
):
    """
    Generate a pseudo-random disturbance signal with smooth transitions.

    The signal begins with a transient period at zero, followed by randomly
    signed levels. Consecutive levels are connected by a smooth fifth-order
    transition, and each level is held for a randomly varied duration.

    Parameters
    ----------
    dt : float
        Sampling interval in seconds. Must be positive.
    changing_time : float, optional
        Approximate duration of each transition between levels, in seconds.
        Defaults to 0.5.
    steady_time : float, optional
        Nominal duration of each constant-level segment, in seconds.
        Defaults to 2.0.
    n_steps : int, optional
        Number of randomly generated disturbance levels. Defaults to 30.
    step_amplitude : float, optional
        Amplitude of the disturbance levels. Defaults to 50.0.
    seed : int, None or numpy.random.Generator, optional
        Seed of the random levels and durations. The same seed gives the same
        signal. ``None`` draws fresh entropy. Passing a ``Generator`` continues
        its sequence, which is how several disturbances are drawn reproducibly
        one after another. Defaults to 0.

    Returns
    -------
    t : ndarray
        Time vector in seconds.
    u : ndarray
        Disturbance values sampled at the times in ``t``.

    Examples
    --------
    >>> t, u = get_prbs_ident_disturbance(
    ...     dt=0.01, changing_time=0.2, steady_time=0.5, n_steps=2
    ... )
    >>> t.shape == u.shape
    True
    """
    if np.round(changing_time / dt) <= 10:
        print(
            "Warning: changing_time is too short for the given dt. Consider increasing changing_time or decreasing dt."
        )

    rng = _make_rng(seed)
    n_transient_cycles = (
        5  # Number of initial cycles for stabilization (without disturbance)
    )
    magnitudes = step_amplitude * (2 * rng.random(n_steps + 1) - 1)
    signs = np.where(rng.random(n_steps + 1) < 0.5, -1, 1)
    values = magnitudes * signs
    values = np.concatenate((np.array(n_transient_cycles * [0.0]), values))

    n_changing = np.round(changing_time / dt).astype(int)
    n_changing = max(n_changing, 2)

    u = np.array([])

    for step in range(values.size - 1):
        curr_steady_time = steady_time * (0.9 * rng.random() + 0.1)

        n_steady = np.round(curr_steady_time / dt).astype(int)
        n_steady = max(n_steady, 2)
        n_steady_half = np.round(n_steady / 2).astype(int)

        u_0 = values[step] * np.ones(n_steady_half)
        u_2 = values[step + 1] * np.ones(n_steady - n_steady_half)

        t_changing = np.linspace(0, 1, n_changing)
        d_value = values[step + 1] - values[step]
        u_1 = (
            d_value * (t_changing**3 * (10.0 - 15.0 * t_changing + 6.0 * t_changing**2))
            + values[step]
        )

        u = np.concatenate((u, u_0, u_1, u_2))

    t = dt * np.arange(0, u.size)

    return t, u


def get_chirp_ident_disturbance(dt, duration, amplitude, min_frequency, max_frequency):
    """
    Generate a logarithmic chirp disturbance signal.

    The signal starts at zero and sweeps from ``min_frequency`` to
    ``max_frequency`` with constant amplitude.

    Parameters
    ----------
    dt : float
        Sampling interval in seconds. Must be positive.
    duration : float
        Signal duration in seconds. Must be positive.
    amplitude : float
        Chirp amplitude.
    min_frequency : float
        Initial frequency in Hz. Must be positive.
    max_frequency : float
        Final frequency in Hz. Must be greater than ``min_frequency``. A
        warning is issued if it exceeds the Nyquist frequency.

    Returns
    -------
    t : ndarray
        Time vector in seconds.
    u : ndarray
        Disturbance values sampled at the times in ``t``.

    Raises
    ------
    ValueError
        If ``dt``, ``duration`` or the frequency range is invalid.

    Examples
    --------
    >>> t, u = get_chirp_ident_disturbance(
    ...     dt=0.001, duration=2.0, amplitude=1e-5, min_frequency=1, max_frequency=100
    ... )
    >>> t.size, u.size
    (2001, 2001)
    """
    if dt <= 0:
        raise ValueError("'dt' must be positive.")
    if duration <= 0:
        raise ValueError("'duration' must be positive.")
    if not 0 < min_frequency < max_frequency:
        raise ValueError(
            "The chirp frequencies must satisfy 0 < min_frequency < max_frequency."
        )
    nyquist_frequency = 1 / (2 * dt)
    if max_frequency > nyquist_frequency:
        warn(
            f"The chirp maximum frequency ({max_frequency:g} Hz) exceeds the Nyquist "
            f"frequency ({nyquist_frequency:g} Hz). Reduce it or decrease dt."
        )

    t = dt * np.arange(round(duration / dt) + 1)
    u = amplitude * chirp(
        t,
        f0=min_frequency,
        f1=max_frequency,
        t1=float(t[-1]),
        method="logarithmic",
        phi=-90,
    )

    return t, u


def get_ident_disturbance(dt, method, **kwargs):
    """
    Generate the identification disturbance required by a method.

    Parameters
    ----------
    dt : float
        Sampling interval in seconds.
    method : str
        Identification method. ``"freq"`` uses a logarithmic chirp, and any
        other method uses the pseudo-random signal.
    **kwargs
        Arguments of :func:`get_chirp_ident_disturbance` or
        :func:`get_prbs_ident_disturbance`.

    Returns
    -------
    t : ndarray
        Time vector in seconds.
    u : ndarray
        Disturbance values sampled at the times in ``t``.

    Examples
    --------
    >>> t, u = get_ident_disturbance(
    ...     0.001,
    ...     "freq",
    ...     duration=1.0,
    ...     amplitude=1e-5,
    ...     min_frequency=1,
    ...     max_frequency=100,
    ... )
    >>> t.size
    1001
    """
    if method.lower() == "freq":
        return get_chirp_ident_disturbance(dt, **kwargs)
    return get_prbs_ident_disturbance(dt, **kwargs)


DISTURBANCE_TIME_TOLERANCE = 1e-6


def resolve_disturbance_signal(signal, dt=None):
    """
    Validate a user-supplied disturbance and return its time vector and sampling step.

    Parameters
    ----------
    signal : tuple or array_like
        Either ``(t, u)``, with the sampling instants ``t`` and the values ``u``, or a
        one-dimensional array ``u`` sampled at ``dt``.
    dt : float, optional
        Sampling interval, in seconds. Required when ``signal`` is an array alone. If
        ``signal`` is ``(t, u)``, it must match the spacing of ``t``.

    Returns
    -------
    t : numpy.ndarray
        Sampling instants, starting at zero. They are returned as given, not rebuilt.
    u : numpy.ndarray
        Disturbance values, with the same number of samples as ``t``.
    dt : float
        Sampling interval, in seconds.

    Raises
    ------
    ValueError
        If the shapes differ, there are fewer than two samples, a value is not finite,
        ``t`` does not start at zero or is not uniformly spaced, or ``dt`` disagrees
        with ``t``.

    Warns
    -----
    UserWarning
        If the first value of ``u`` is not close to zero. The identification assumes a
        zero initial state, so such a start biases the fit.
    """
    if (
        isinstance(signal, (tuple, list))
        and len(signal) == 2
        and np.ndim(signal[0]) == 1
    ):
        t = np.asarray(signal[0], dtype=float)
        u = np.asarray(signal[1], dtype=float)
    else:
        if dt is None:
            if np.ndim(signal) == 2:
                raise ValueError(
                    "A two-row array is not read as (t, u). Pass the pair as a tuple "
                    "(t, u) or a list [t, u]."
                )
            raise ValueError(
                "'dt' is required when the disturbance is given without its time vector."
            )
        u = np.asarray(signal, dtype=float)
        t = None
    if dt is not None and not (np.isfinite(dt) and dt > 0):
        raise ValueError("'dt' must be a positive, finite number.")
    if u.ndim != 1:
        raise ValueError("The disturbance values must be a one-dimensional array.")
    if u.size < 2:
        raise ValueError("The disturbance must have at least 2 samples.")
    if not np.all(np.isfinite(u)):
        raise ValueError("The disturbance values must be finite.")

    if t is None:
        dt = float(dt)
        t = np.arange(u.size) * dt
    else:
        if t.ndim != 1 or t.size != u.size:
            raise ValueError(
                "The time vector and the disturbance must have the same length."
            )
        if not np.all(np.isfinite(t)):
            raise ValueError("The time vector must be finite.")
        if t[0] != 0:
            raise ValueError("The time vector must start at zero.")
        spacing = (t[-1] - t[0]) / (u.size - 1)
        if spacing <= 0:
            raise ValueError("The time vector must be increasing.")
        if np.max(np.abs(np.diff(t) - spacing)) > DISTURBANCE_TIME_TOLERANCE * spacing:
            raise ValueError(
                "The time vector must be uniformly spaced (relative tolerance 1e-6)."
            )
        if dt is not None and abs(dt - spacing) > DISTURBANCE_TIME_TOLERANCE * spacing:
            raise ValueError(
                f"'dt' ({dt:g} s) does not match the spacing of the time vector "
                f"({spacing:g} s)."
            )
        dt = float(spacing)

    if abs(u[0]) > 1e-3 * np.max(np.abs(u)):
        warn(
            "The disturbance does not start near zero. The identification assumes a "
            "zero initial state, so the first samples bias the fit."
        )
    return t, u, dt


def estimate_excitation_band(t, u, threshold_db=-40.0):
    """
    Estimate the frequency band in which a disturbance has energy.

    The amplitude spectrum of ``u`` is computed with a Hann window, after the mean is
    removed. The band is the smallest interval that contains every frequency whose
    amplitude is at least ``threshold_db`` below the largest one. Only the disturbance
    is used, never the measured response.

    Parameters
    ----------
    t : array_like
        Uniformly spaced sampling instants, with shape (N,).
    u : array_like
        Disturbance values, with shape (N,).
    threshold_db : float, optional
        Threshold relative to the largest amplitude, in dB. Default is -40.

    Returns
    -------
    tuple of float
        Lower and upper frequencies of the band, in Hz.

    Raises
    ------
    ValueError
        If the disturbance is constant or null, so that it has no band.
    """
    t = np.asarray(t, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    n = u.size
    dt = (t[-1] - t[0]) / (n - 1)
    freqs = np.fft.rfftfreq(n, d=dt)
    spectrum = np.abs(np.fft.rfft((u - np.mean(u)) * np.hanning(n)))
    spectrum[0] = 0.0
    peak = spectrum.max()
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("The disturbance has no frequency content to estimate a band.")
    inside = np.flatnonzero(spectrum >= peak * 10.0 ** (threshold_db / 20.0))
    return float(freqs[inside[0]]), float(freqs[inside[-1]])


def _zoh_matrices(A, B, dt):
    """
    Return the exact zero-order-hold matrices of a continuous system.

    The discrete state is ``x[k+1] = Ad x[k] + Bd u[k]``, with ``Ad`` and ``Bd``
    taken from the exponential of the augmented matrix ``[[A dt, B dt], [0, 0]]``.

    Parameters
    ----------
    A : ndarray, shape (n, n)
        State matrix.
    B : ndarray, shape (n, m)
        Input matrix.
    dt : float
        Sampling interval in seconds.

    Returns
    -------
    Ad, Bd : ndarray
        Discrete state and input matrices.
    """
    n, m = B.shape
    augmented = np.zeros((n + m, n + m))
    augmented[:n, :n] = A * dt
    augmented[:n, n:] = B * dt
    exponential = expm(augmented)
    return exponential[:n, :n], exponential[:n, n:]


def zoh_forced_response(system, T, U, block_size=50_000):
    """
    Simulate a linear system with a zero-order-hold input.

    Each input sample is held constant over its sampling interval, which is how
    the magnetic-bearing data are generated and identified. The response is the
    exact zero-order-hold discretization. ``control.forced_response`` interpolates
    the input linearly instead, so the two responses differ.

    The samples are simulated in blocks of ``block_size``. The state is carried
    from one block to the next, so the result does not depend on the block size.
    Only the outputs are returned and only one block of state history is kept in
    memory, instead of the whole ``N x n`` history.

    Parameters
    ----------
    system : control.TransferFunction or control.StateSpace
        Linear time-invariant system.
    T : array_like
        Uniformly spaced sampling instants, with shape (N,).
    U : array_like
        Input, with shape (N,) for one input or (m, N) for m inputs, in the layout
        of ``control.forced_response``.
    block_size : int, optional
        Number of samples simulated at once. Default is 50 000.

    Returns
    -------
    numpy.ndarray
        Outputs with shape (N,) for one output, or (p, N) for p outputs, in the
        layout of ``control.forced_response(...).outputs``.
    """
    ss = ct.ss(system)
    t = np.asarray(T, dtype=float).ravel()
    u = np.asarray(U, dtype=float)
    u = u.reshape(1, -1) if u.ndim == 1 else u
    if ss.nstates == 0:
        y = np.asarray(ss.D, dtype=float) @ u
    else:
        C = np.asarray(ss.C, dtype=float)
        D = np.asarray(ss.D, dtype=float)
        Ad, Bd = _zoh_matrices(
            np.asarray(ss.A, float), np.asarray(ss.B, float), t[1] - t[0]
        )
        x = np.zeros(ss.nstates)
        y = np.empty((C.shape[0], t.size))
        for start in range(0, t.size, block_size):
            stop = min(start + block_size, t.size)
            Bu = Bd @ u[:, start:stop]
            states = np.empty((stop - start, x.size))
            for k in range(stop - start):
                states[k] = x
                x = Ad @ x + Bu[:, k]
            y[:, start:stop] = C @ states.T + D @ u[:, start:stop]
    return y[0] if y.shape[0] == 1 else y


def _balanced_ss(system):
    """
    Return a balanced state-space realization of a linear system.

    The balancing is a diagonal similarity transform, so the input-output map is
    unchanged. It handles the large spread of coefficients of high-order models.

    Parameters
    ----------
    system : control.TransferFunction or control.StateSpace
        Linear time-invariant system.

    Returns
    -------
    control.StateSpace
        Balanced realization. A system without states is returned unchanged.

    Examples
    --------
    >>> system = ct.tf([1.0], [1.0, 2.0])
    >>> balanced = _balanced_ss(system)
    >>> bool(np.allclose(ct.evalfr(balanced, 1j), ct.evalfr(system, 1j)))
    True
    """
    system = ct.ss(system)
    if system.nstates == 0:
        return system
    A, (scale, _) = matrix_balance(system.A, permute=False, separate=True)
    return ct.ss(
        A,
        system.B / scale[:, None],
        system.C * scale,
        system.D,
    )


def _check_required_arguments(method, required):
    """
    Raise ``ValueError`` if a required argument of an identification method is missing.

    Parameters
    ----------
    method : str
        Name of the identification method, used in the message.
    required : dict
        Argument names mapped to their values. A value of ``None`` means missing.

    Raises
    ------
    ValueError
        If any argument is ``None``.

    Examples
    --------
    >>> _check_required_arguments("time", {"n_poles": 2, "n_zeros": None})
    Traceback (most recent call last):
    ...
    ValueError: Method 'time' requires: n_zeros.
    """
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Method '{method}' requires: {', '.join(missing)}.")


class SystemIdentification:
    """
    Identify dynamic systems from input and output data.

    The class supports two identification algorithms:

    - ``"time"``: fit of a transfer function to the closed-loop time response,
      with ``time_tfest``.
    - ``"freq"``: fit of a transfer function of chosen order to the open-loop
      frequency response recovered from closed-loop data.

    Parameters
    ----------
    i_ref : array_like
        Reference input data, such as the bearing current.
    y_ref : array_like
        Reference output data, such as the measured displacement.
    t_ref : array_like
        Reference time vector corresponding to ``i_ref`` and ``y_ref``.
    d_ref : array_like, optional
        Disturbance added to the measured displacement (sensor disturbance).
        Required only by ``"freq"``.
    bearing : ross.MagneticBearingElement, optional
        Magnetic bearing of the identified axis. Its
        ``get_analog_controller()`` method provides the controller. Required
        only by ``"freq"``.

    Examples
    --------
    >>> t = np.arange(10, dtype=float) * 0.01
    >>> current = np.zeros(t.size)
    >>> displacement = np.zeros(t.size)
    >>> identification = SystemIdentification(current, displacement, t)
    """

    def __init__(self, i_ref, y_ref, t_ref, d_ref=None, bearing=None):
        """
        Initialize a system-identification object.

        Parameters
        ----------
        i_ref : array_like
            Reference input data, such as the bearing current.
        y_ref : array_like
            Reference output data, such as the measured displacement.
        t_ref : array_like
            Reference time vector corresponding to ``i_ref`` and ``y_ref``.
        d_ref : array_like, optional
            Sensor disturbance applied during the experiment. Required only by
            the ``"freq"`` method.
        bearing : ross.MagneticBearingElement, optional
            Magnetic bearing of the identified axis, which provides the
            controller. Required only by the ``"freq"`` method.

        Notes
        -----
        The reference arrays are stored as provided and are used by all
        identification methods. They must have compatible lengths.

        Examples
        --------
        >>> t = np.arange(5, dtype=float) * 0.01
        >>> identification = SystemIdentification(
        ...     np.zeros(5), np.zeros(5), t
        ... )
        """
        self.i_ref = i_ref  # Reference input data (current)
        self.y_ref = y_ref  # Reference output data (displacement)
        self.t_ref = t_ref  # Reference time vector
        self.d_ref = d_ref  # Sensor disturbance, used only by "freq"
        self.bearing = bearing  # Controller source, used only by "freq"

        self.freq_data = None  # Frequency responses computed by "freq"

        self.result = None  # Result object from the optimization

    def _fitness(self, y_pred):
        """Calculate the model fitness against the reference output.

        Fitness is expressed as a percentage based on the norm of the
        prediction error relative to the norm of the reference output after
        removing its mean.  A perfect prediction has a fitness of 100.0.  If
        the reference output is constant, the fitness is defined as 0.0.

        Parameters
        ----------
        y_pred : array_like
            Model-predicted output corresponding to ``self.y_ref``.

        Returns
        -------
        fitness : float
            Fitness value in percent.

        Examples
        --------
        >>> t = np.arange(3, dtype=float)
        >>> identification = SystemIdentification(
        ...     np.zeros(3), np.array([1.0, 2.0, 4.0]), t
        ... )
        >>> identification._fitness(np.array([1.0, 2.0, 4.0]))
        100.0

        A constant reference signal has no variation for comparison, so its
        fitness is defined as zero:

        >>> identification = SystemIdentification(
        ...     np.zeros(3), np.ones(3), t
        ... )
        >>> identification._fitness(np.zeros(3))
        0.0
        """
        y_ref = np.asarray(self.y_ref)
        y_pred = np.asarray(y_pred)
        reference_norm = np.linalg.norm(y_ref - np.mean(y_ref))
        if reference_norm == 0:
            return 0.0
        return float(100 * (1 - np.linalg.norm(y_ref - y_pred) / reference_norm))

    def simulate_closed_loop(self, model, t, d):
        """
        Simulate a plant model in closed loop with the bearing controller.

        The disturbance is added to the measured displacement, so the
        controller output is ``u = -C (y + d)`` and the displacement is
        ``y = -G C / (1 + G C) d``. The closed loop is simulated because the
        open-loop plant of a magnetic bearing is usually unstable. The
        simulation starts from zero initial conditions.

        Parameters
        ----------
        model : control.TransferFunction or control.StateSpace
            Open-loop plant model, from current to displacement.
        t : array_like
            Evenly spaced time vector in seconds.
        d : array_like
            Sensor disturbance at the times in ``t``.

        Returns
        -------
        y : ndarray
            Simulated displacement.

        Raises
        ------
        ValueError
            If no bearing was given at initialization.

        Warns
        -----
        UserWarning
            If the closed loop is unstable, in which case the response
            diverges.

        Examples
        --------
        >>> from types import SimpleNamespace
        >>> bearing = SimpleNamespace(get_analog_controller=lambda: ct.tf([3.0], [1.0]))
        >>> t = np.arange(0, 10, 0.01)
        >>> identification = SystemIdentification(None, None, t, bearing=bearing)
        >>> plant = ct.tf([1.0], [1.0, -1.0])
        >>> y = identification.simulate_closed_loop(plant, t, np.ones(t.size))
        >>> bool(np.isclose(y[-1], -1.5))
        True
        """
        if self.bearing is None:
            raise ValueError("'bearing' is required to simulate the closed loop.")

        # State space avoids the loss of precision of polynomial products. The
        # balancing handles the large coefficient spread of high-order models.
        loop = ct.ss(model) * ct.ss(self.bearing.get_analog_controller())
        closed_loop = -ct.feedback(loop, 1)
        if closed_loop.nstates > 0:
            closed_loop = _balanced_ss(closed_loop)

            poles = np.linalg.eigvals(closed_loop.A)
            # Tolerance for rounding errors in poles near the origin.
            if np.max(poles.real) > 1e-10 * np.max(np.abs(poles)):
                warn(
                    "The closed loop with the identified model is unstable. Its time "
                    "response diverges and the time-domain fitness is meaningless."
                )

        return np.asarray(zoh_forced_response(closed_loop, t, d))

    def _identify_freq(
        self,
        n_poles=None,
        n_zeros=None,
        min_frequency=None,
        max_frequency=None,
        **tfest_kwargs,
    ):
        """
        Identify the open-loop plant from closed-loop frequency-response data.

        The closed-loop response ``T = Y / D`` between the sensor disturbance
        and the displacement is converted to the open-loop plant with the known
        controller ``C``:

            G = -T / (C (1 + T))

        A transfer function is then fitted to ``G`` with
        :func:`ross.bearings.magnetic.tfest.tfest`. Unstable models are
        accepted, because the open-loop plant of a magnetic bearing is usually
        unstable.

        Parameters
        ----------
        n_poles, n_zeros : int
            Number of poles and zeros of the model. Required.
        min_frequency, max_frequency : float
            Frequency range, in Hz, excited by the disturbance. Required. Only
            the data within this range are used by the fit.
        **tfest_kwargs
            Additional options of ``tfest``. When ``input_delay`` is given,
            the returned model does not contain the delay.

        Returns
        -------
        tuple
            Identified transfer function, its frequency-domain fit in percent
            (the ``fit_percent`` of the fit to the open-loop response), and
            ``None``, because no time response is predicted.

        Raises
        ------
        ValueError
            If a required argument, ``d_ref`` or ``bearing`` is missing, or if
            there are no data in the frequency range.

        Notes
        -----
        The fit is done only on the open-loop response ``G`` within the chirp
        band. The time-domain validation is not done on the identification
        record, because the chirp is the data used by the fit. The caller
        validates the model with another disturbance.

        The frequency responses are stored in :attr:`freq_data` and the fit
        result in :attr:`result`.
        """
        required = {
            "n_poles": n_poles,
            "n_zeros": n_zeros,
            "min_frequency": min_frequency,
            "max_frequency": max_frequency,
            "d_ref": self.d_ref,
            "bearing": self.bearing,
        }
        _check_required_arguments("freq", required)

        print("Starting identification using the frequency response...")
        tic = time.time()

        f, _, _, closed_loop_fr, _ = compute_freq_resp(
            np.asarray(self.t_ref), np.asarray(self.y_ref), np.asarray(self.d_ref)
        )
        # Outside the excited range the response is only numerical noise.
        in_range = (f > 0) & (f >= min_frequency) & (f <= max_frequency)
        if not np.any(in_range):
            raise ValueError(
                f"There are no data between {min_frequency} and {max_frequency} Hz."
            )
        f = f[in_range]
        closed_loop_fr = closed_loop_fr[in_range]
        w = 2 * np.pi * f

        magnitude, phase, _ = ct.frequency_response(
            self.bearing.get_analog_controller(), w
        )
        controller_fr = np.atleast_1d(np.squeeze(magnitude * np.exp(1j * phase)))
        open_loop_fr = -closed_loop_fr / (controller_fr * (1 + closed_loop_fr))

        self.freq_data = {
            "f": f,
            "closed_loop_fr": closed_loop_fr,
            "controller_fr": controller_fr,
            "open_loop_fr": open_loop_fr,
        }

        self.result = tfest(w, open_loop_fr, n_poles, n_zeros, **tfest_kwargs)
        model = self.result.to_tf()
        toc = time.time()

        print(f"Identification finished in: {toc - tic:.2f} s")
        print(f"Frequency-domain fit: {self.result.fit_percent:.4f}")
        return model, self.result.fit_percent, None

    def _identify_time(self, n_poles=None, n_zeros=None, **time_tfest_kwargs):
        """
        Identify the open-loop plant from closed-loop time-domain data.

        The full record of the current and the displacement is fitted with
        :func:`ross.bearings.magnetic.time_tfest.time_tfest`. The excitation of
        the loop is the reference ``r = -C d``, obtained by filtering the sensor
        disturbance ``d`` with the controller ``C`` from rest. Unstable models are
        accepted, because the open-loop plant of a magnetic bearing is usually
        unstable.

        Parameters
        ----------
        n_poles, n_zeros : int
            Number of poles and zeros of the model. Required.
        **time_tfest_kwargs
            Additional options of ``time_tfest``, such as ``init_method``.

        Returns
        -------
        tuple
            Identified transfer function, its time-domain fitness in percent, and
            the predicted output.

        Raises
        ------
        ValueError
            If a required argument, ``d_ref`` or ``bearing`` is missing.

        Notes
        -----
        The record must start at rest and without a mean level, because
        ``time_tfest`` assumes a zero initial state and does not remove the mean.
        This matters most for experimental data.

        The predicted output is the closed-loop displacement obtained with
        :meth:`simulate_closed_loop`, and the fitness compares it with ``y_ref``.
        The fit result is stored in :attr:`result`.

        Examples
        --------
        >>> identification = SystemIdentification(
        ...     np.zeros(3), np.zeros(3), np.arange(3.0)
        ... )
        >>> identification._identify_time()
        Traceback (most recent call last):
        ...
        ValueError: Method 'time' requires: n_poles, n_zeros, d_ref, bearing.
        """
        required = {
            "n_poles": n_poles,
            "n_zeros": n_zeros,
            "d_ref": self.d_ref,
            "bearing": self.bearing,
        }
        _check_required_arguments("time", required)

        print("Starting identification using the time response...")
        tic = time.time()

        controller = self.bearing.get_analog_controller()
        t = np.asarray(self.t_ref, dtype=float)
        d = np.asarray(self.d_ref, dtype=float)
        excitation = np.asarray(
            zoh_forced_response(_balanced_ss(-controller), t, d)
        ).ravel()

        self.result = time_tfest(
            t,
            self.i_ref,
            self.y_ref,
            n_poles,
            n_zeros,
            controller=controller,
            r=excitation,
            **time_tfest_kwargs,
        )
        model = self.result.to_tf()
        toc = time.time()

        model_response = self.simulate_closed_loop(model, self.t_ref, self.d_ref)
        fitness = self._fitness(model_response)
        print(f"Identification finished in: {toc - tic:.2f} s")
        print(
            f"Time-domain fit: {self.result.fit_percent:.4f} | "
            f"Time-domain fitness: {fitness:.4f}"
        )
        return model, fitness, model_response

    def identify(self, method, **kwargs):
        """
        Run a selected system-identification algorithm.

        Executes one of the available identification methods using the
        reference data supplied at initialization.

        Parameters
        ----------
        method : str
            Method to use: ``"time"`` for the closed-loop time-response fit, or
            ``"freq"`` for the frequency-response fit.
        **kwargs
            Method-specific options. ``"time"`` requires ``n_poles`` and
            ``n_zeros``, and accepts the options of ``time_tfest``. ``"freq"``
            requires ``n_poles``, ``n_zeros``, ``min_frequency`` and
            ``max_frequency`` (in Hz), and accepts the options of ``tfest``.

        Returns
        -------
        tuple
            Identified system model, its fitness in percent, and the predicted
            output over the identification time vector. For ``"time"``, the
            fitness is the time-domain fitness on the identification record and
            the predicted output is that record's response. For ``"freq"``, the
            fitness is the frequency-domain fit of the open-loop response, and
            the predicted output is ``None``.

        Raises
        ------
        ValueError
            If ``method`` is unknown or an argument required by ``"time"`` or
            ``"freq"`` is missing.

        Examples
        --------
        >>> identification = SystemIdentification(
        ...     np.zeros(3), np.zeros(3), np.arange(3.0)
        ... )
        >>> identification.identify(method="unknown")
        Traceback (most recent call last):
        ...
        ValueError: Unknown method 'unknown'. Use 'time' or 'freq'.
        """
        identification_methods = {
            "time": self._identify_time,
            "freq": self._identify_freq,
        }

        try:
            identify_method = identification_methods[method.lower()]
        except KeyError:
            raise ValueError(
                f"Unknown method '{method}'. Use 'time' or 'freq'."
            ) from None
        return identify_method(**kwargs)
