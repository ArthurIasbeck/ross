"""Transfer-function identification of the magnetic bearings of a rotor.

This module provides :class:`AmbSystemIdentification`, which identifies one model for
each direction of every magnetic bearing of a rotor with the ``"time"``, ``"freq"``
and ``"reduce"`` methods, and the helpers that generate the identification
disturbances.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Optional
from warnings import warn

import numpy as np
import control as ct
from scipy.signal import chirp

from ross.bearings.magnetic.amb_utils import fit_percent, get_ambs
from ross.bearings.magnetic.reduce_model import ReduceModel
from ross.bearings.magnetic.system_identification import (
    _balanced_ss,
    _make_rng,
    estimate_excitation_band,
    get_ident_disturbance,
    get_prbs_ident_disturbance,
    resolve_disturbance_signal,
    SystemIdentification,
    zoh_forced_response,
)
from ross.utils import compute_abs_phase, compute_freq_resp

# Options forwarded to ``tfest`` by the "freq" method.
TFEST_OPTIONS = ("input_delay", "max_nfev", "sk_max_iter", "sk_tol")

# Options forwarded to ``time_tfest`` by the "time" method.
TIME_TFEST_OPTIONS = (
    "init_method",
    "iv_max_iter",
    "iv_tol",
    "max_nfev",
    "omega_c",
)

# Duration, in seconds, of the frequency-response validation chirp of "time". A
# short identification record gave a poor frequency-response fit; the duration
# was chosen empirically.
TIME_CHIRP_DURATION = 30.0

# Kwargs that a user-supplied ``disturbance_signal`` replaces, by method. The other
# generator kwargs still apply to the signals that remain generated.
USER_DISTURBANCE_CONFLICTS = {
    "time": (
        "disturbance_step_amplitude",
        "disturbance_changing_time",
        "disturbance_steady_time",
        "disturbance_n_steps",
    ),
    "freq": ("disturbance_chirp_amplitude", "disturbance_chirp_duration"),
    "reduce": (
        "disturbance_step_amplitude",
        "disturbance_changing_time",
        "disturbance_steady_time",
        "disturbance_n_steps",
    ),
}


@dataclass
class _DataDrivenSettings:
    """Options shared by every direction of the ``"time"`` and ``"freq"`` methods.

    Instances are built by :meth:`AmbSystemIdentification._data_driven_settings`.

    Attributes
    ----------
    method : str
        ``"time"`` or ``"freq"``.
    dt : float
        Sampling interval, in seconds.
    speed : float
        Rotor speed, in rad/s.
    num_modes : int
        Number of modes of the rotor model.
    ident_disturbance_kwargs : dict
        Keyword arguments of the generated identification disturbance.
    prbs_kwargs : dict
        Keyword arguments of the PRBS disturbances, including their shared generator.
    identify_kwargs : dict
        Keyword arguments of the identification method.
    chirp_amplitude : float
        Amplitude of the chirp that gives the frequency response of ``"time"``.
    chirp_min_frequency, chirp_max_frequency : float
        Frequency range, in Hz, of the generated chirp.
    time_chirp_duration : float
        Duration, in seconds, of the chirp of ``"time"``.
    band_explicit : bool
        Whether the user gave the frequency band of the user disturbances.
    band_threshold_db : float
        Threshold, in dB, used to estimate the band of a user disturbance.
    user_disturbances : dict or None
        Resolved user disturbances by direction key, or ``None``.
    """

    method: str
    dt: float
    speed: float
    num_modes: int
    ident_disturbance_kwargs: dict
    prbs_kwargs: dict
    identify_kwargs: dict
    chirp_amplitude: float
    chirp_min_frequency: float
    chirp_max_frequency: float
    time_chirp_duration: float
    band_explicit: bool
    band_threshold_db: float
    user_disturbances: Optional[dict]


def _effective_open_loop_response(closed_loop, controller, omega):
    """Return the effective open-loop response ``G = -T / (C (1 + T))``.

    ``T`` is the closed-loop FRF ``y / d`` of a direction, and ``C`` is the analog
    controller of the bearing that holds it. The same relation is used by ``"time"``,
    ``"freq"`` and ``"reduce"``, so that every method stores the same quantity.

    Parameters
    ----------
    closed_loop : numpy.ndarray
        Complex closed-loop FRF ``T`` at each frequency.
    controller : control.StateSpace or control.TransferFunction
        Analog controller ``C`` of the bearing.
    omega : numpy.ndarray
        Angular frequencies, in rad/s, at which ``closed_loop`` is evaluated.

    Returns
    -------
    numpy.ndarray
        Complex effective open-loop response at each frequency.
    """
    ctrl_mag, ctrl_phase, _ = ct.frequency_response(controller, omega)
    controller_freq = np.atleast_1d(np.squeeze(ctrl_mag * np.exp(1j * ctrl_phase)))
    return -closed_loop / (controller_freq * (1 + closed_loop))


class AmbSystemIdentification:
    """Coordinate transfer-function identification for magnetic bearings.

    This class groups the data-driven identification and model reduction
    workflows used to obtain one model for each orthogonal direction
    of every magnetic bearing in a rotor.

    Parameters
    ----------
    rotor : ross.Rotor
        Rotor model containing one or more
        :class:`ross.MagneticBearingElement` objects.
    """

    def __init__(self, rotor):
        """Initialize the magnetic-bearing identification coordinator.

        Parameters
        ----------
        rotor : ross.Rotor
            Rotor model whose magnetic bearings will be identified or reduced.
        """
        self.rotor = rotor

    def run_amb_system_identification(self, method, **kwargs):
        """Identify models for the magnetic-bearing directions of the rotor.

        This is the internal coordinator. The parameters, the errors, the excitation
        band and the returned data are described in
        :meth:`ross.Rotor.run_amb_system_identification`, the public entry point.
        """
        from ross import AmbSystemIdentificationResult

        valid_methods = {"time", "freq", "reduce"}
        if method not in valid_methods:
            raise ValueError(
                f"Unknown method '{method}'. Use 'time', 'freq' or 'reduce'."
            )
        self._validate_arguments(method, **kwargs)
        user_disturbances = self._resolve_user_disturbances(method, **kwargs)

        models = {}
        fit = {"time": {}, "freq": {}}
        time_data = {}
        frequency_data = {}

        if method in ["time", "freq"]:
            data_driven_kwargs = {
                **kwargs,
                "method": method,
                "models": models,
                "time_data": time_data,
                "fit": fit,
                "frequency_data": frequency_data,
                "user_disturbances": user_disturbances,
            }
            self._run_amb_tf_data_driven_identification(**data_driven_kwargs)

        elif method == "reduce":
            reduction_kwargs = {
                **kwargs,
                "models": models,
                "fit": fit,
                "time_data": time_data,
                "frequency_data": frequency_data,
                "user_disturbances": user_disturbances,
            }
            self._run_amb_tf_reduction_identification(**reduction_kwargs)

        ambs = get_ambs(self.rotor)
        channel_names = [
            self._amb_axis_key(ambs, index) for index in range(2 * len(ambs))
        ]

        return AmbSystemIdentificationResult(
            models=models,
            fit=fit,
            method=method,
            channel_names=channel_names,
            time_data=time_data,
            frequency_data=frequency_data,
            seed=kwargs.get("seed", 0),
        )

    @staticmethod
    def _validate_arguments(method, **kwargs):
        """Check the arguments of every method before any simulation."""
        if "hold" in kwargs:
            raise TypeError(
                "'hold' was removed. The input between samples is always held constant "
                "(zero-order hold)."
            )
        user_signal = kwargs.get("disturbance_signal") is not None
        if "disturbance_band_threshold_db" in kwargs and not user_signal:
            raise ValueError(
                "'disturbance_band_threshold_db' requires 'disturbance_signal'."
            )
        if user_signal:
            conflicts = [
                name
                for name in USER_DISTURBANCE_CONFLICTS.get(method, ())
                if kwargs.get(name) is not None
            ]
            if conflicts:
                raise ValueError(
                    f"'disturbance_signal' replaces the generated disturbance of method "
                    f"'{method}'. Remove: {', '.join(conflicts)}."
                )
            explicit_band = [
                kwargs.get("disturbance_chirp_min_frequency") is not None,
                kwargs.get("disturbance_chirp_max_frequency") is not None,
            ]
            if method in ("time", "freq") and sum(explicit_band) == 1:
                raise ValueError(
                    "'disturbance_chirp_min_frequency' and "
                    "'disturbance_chirp_max_frequency' must be given together, or both "
                    "omitted."
                )
        if method not in ("time", "freq"):
            return
        required = ["n_poles", "n_zeros"]
        if method == "freq" and not user_signal:
            required.append("disturbance_chirp_duration")
        missing = [name for name in required if kwargs.get(name) is None]
        if missing:
            raise ValueError(f"Method '{method}' requires: {', '.join(missing)}.")

    def _resolve_user_disturbances(self, method, **kwargs):
        """Validate ``disturbance_signal`` for every direction.

        Returns ``None`` when no signal is given. Otherwise returns a dictionary that
        maps each direction key to ``(t, u, dt)``. A single signal is used for every
        direction. A dictionary must contain every direction key.
        """
        signal = kwargs.get("disturbance_signal")
        if signal is None:
            return None

        ambs = get_ambs(self.rotor)
        keys = [self._amb_axis_key(ambs, i) for i in range(2 * len(ambs))]
        dt = kwargs.get("dt")
        if isinstance(signal, dict):
            unknown = sorted(set(signal) - set(keys))
            if unknown:
                raise ValueError(
                    f"Unknown keys in 'disturbance_signal': {unknown}. Expected the "
                    f"direction keys {keys}."
                )
            missing = [key for key in keys if key not in signal]
            if missing:
                raise ValueError(
                    f"'disturbance_signal' is missing the directions {missing}."
                )
            resolved = {
                key: resolve_disturbance_signal(signal[key], dt) for key in keys
            }
        else:
            single = resolve_disturbance_signal(signal, dt)
            resolved = dict.fromkeys(keys, single)

        steps = [step for _, _, step in resolved.values()]
        if max(steps) - min(steps) > 1e-6 * min(steps):
            raise ValueError(
                "All disturbances in 'disturbance_signal' must share one sampling interval."
            )
        if method == "reduce" and len({len(u) for _, u, _ in resolved.values()}) > 1:
            raise ValueError(
                "All directions of 'disturbance_signal' must have the same number of samples."
            )
        return resolved

    def _run_amb_tf_reduction_identification(self, **kwargs):
        """Build and reduce one model for each magnetic-bearing direction.

        This method builds full and reduced MIMO models, compares their
        effective open-loop frequency responses, obtained from the closed-loop
        FRF of each model as in ``"freq"``, and simulates each model in its own
        closed loop under the same generated sensor disturbances. The reduced model's
        control currents and both models' displacement outputs are stored in
        ``time_data``. Frequency responses, time and frequency fitness values,
        and models are stored in their corresponding dictionaries.

        This is an internal helper called by
        :meth:`run_amb_system_identification` when ``method="reduce"``.  The
        dictionaries passed as arguments are modified in place; the method has
        no explicit return value.

        Parameters
        ----------
        num_modes : int, optional
            Number of modes retained in the reduced model. Default is 10.
        speed : float, optional
            Rotor speed, in rad/s, used to build the original and reduced
            models. Default is 0.
        dt : float, optional
            Sampling interval, in seconds, used for the disturbance and
            time-response simulation. Default is 1e-3.
        disturbance_changing_time, disturbance_steady_time : float, optional
            Transition and nominal steady durations of generated disturbance
            steps. Defaults are 0.5 and 5 seconds, respectively.
        disturbance_n_steps : int, optional
            Number of disturbance steps. Default is 60.
        disturbance_step_amplitude : float, optional
            Amplitude scale of disturbance steps. Default is ``10e-6``.
        models : dict
            Dictionary to receive the full and reduced MIMO models.
        time_data : dict
            Dictionary to receive time-domain disturbance, current, and
            displacement signals indexed by magnetic-bearing direction.
        fit : dict
            Dictionary with ``time`` and ``freq`` fitness maps, updated in
            place by direction.
        frequency_data : dict
            Dictionary to receive, for each aligned channel, the effective
            open-loop responses of the full model (measured) and of the reduced
            model (model).

        Returns
        -------
        None
            The input dictionaries contain the generated models and metadata
            after the method completes.

        Examples
        --------
        >>> from ross.bearings.magnetic.amb_models import rotor_example_amb_simple
        >>> from ross.bearings.magnetic.amb_system_identification import (
        ...     AmbSystemIdentification,
        ... )
        >>> rotor = rotor_example_amb_simple()
        >>> identification = AmbSystemIdentification(rotor)
        >>> models, time_data, frequency_data = {}, {}, {}
        >>> fit = {"time": {}, "freq": {}}
        >>> identification._run_amb_tf_reduction_identification(
        ...     num_modes=10,
        ...     speed=600.0,
        ...     models=models,
        ...     time_data=time_data,
        ...     fit=fit,
        ...     frequency_data=frequency_data,
        ... )
        >>> len(models) == 2
        True
        """
        omega_min = kwargs.get("omega_min", 0.01)
        omega_max = kwargs.get("omega_max", 10_000)
        num_freqs = kwargs.get("num_freqs", 1_000)
        speed = kwargs.get("speed", 0)
        num_modes = kwargs.get("num_modes", 10)
        user_disturbances = kwargs.get("user_disturbances")
        if user_disturbances:
            dt = next(iter(user_disturbances.values()))[2]
        else:
            dt = kwargs.get("dt", 1e-3)
        disturbance_changing_time = kwargs.get("disturbance_changing_time", 0.5)
        disturbance_steady_time = kwargs.get("disturbance_steady_time", 5)
        disturbance_n_steps = kwargs.get("disturbance_n_steps", 60)
        disturbance_step_amplitude = kwargs.get(
            "disturbance_step_amplitude", 10e-6
        )
        models = kwargs["models"]
        time_data = kwargs["time_data"]
        fit = kwargs["fit"]
        frequency_data = kwargs["frequency_data"]
        rng = _make_rng(kwargs.get("seed", 0))

        # Build the full-order and reduced rotor models for comparison.
        original_model_builder = ReduceModel(
            rotor=deepcopy(self.rotor), speed=speed, num_modes=-1
        )
        reduced_model_builder = ReduceModel(
            rotor=deepcopy(self.rotor), speed=speed, num_modes=num_modes
        )

        original_model = original_model_builder.build_model()
        reduced_model = reduced_model_builder.build_model()

        # Evaluate the effective open-loop responses over the requested logarithmic
        # frequency range.
        omega = np.logspace(np.log10(omega_min), np.log10(omega_max), num_freqs)

        ambs = get_ambs(self.rotor)
        channel_keys = [self._amb_axis_key(ambs, i) for i in range(2 * len(ambs))]
        n_axes = len(channel_keys)
        frequency_hz = omega / (2 * np.pi)

        # Use each bearing controller on the corresponding pair of axes.
        controllers = [
            ct.ss(amb.get_analog_controller()) for amb in ambs for _ in (0, 1)
        ]
        controller = ct.append(*controllers)

        # Closed loops of both models, with the sensor disturbance d as the input.
        full_output = self._closed_loop_outputs(original_model, controller)
        reduced_output = self._closed_loop_outputs(reduced_model, controller)

        # The aligned curves are the effective open-loop responses G_eff of each
        # model, obtained as in "freq" and "time": the closed-loop FRF T = Y / D is
        # converted to G = -T / (C (1 + T)).
        effective_freq = self._effective_open_loop_freq(
            full_output, controllers, omega, n_axes
        )
        reduced_effective_freq = self._effective_open_loop_freq(
            reduced_output, controllers, omega, n_axes
        )

        for index, input_key in enumerate(channel_keys):
            measured_freq = effective_freq[index]
            model_freq = reduced_effective_freq[index]
            fit["freq"][input_key] = fit_percent(measured_freq, model_freq)
            abs_freq, phase_freq = compute_abs_phase(measured_freq)
            model_abs_freq, model_phase_freq = compute_abs_phase(model_freq)
            frequency_data[input_key] = {
                "f": frequency_hz,
                "abs_freq": abs_freq,
                "phase_freq": phase_freq,
                "freq": measured_freq,
                "model_magnitude": model_abs_freq,
                "model_phase": model_phase_freq,
            }

        # Keep both models available on the returned identification result.
        models["reduced_model"] = reduced_model
        models["original_model"] = original_model

        # Generate an independent sensor disturbance for each MIMO direction.
        if user_disturbances:
            disturbances = [
                (user_disturbances[key][0], user_disturbances[key][1])
                for key in channel_keys
            ]
        else:
            disturbances = [
                get_prbs_ident_disturbance(
                    dt,
                    changing_time=disturbance_changing_time,
                    steady_time=disturbance_steady_time,
                    n_steps=disturbance_n_steps,
                    step_amplitude=disturbance_step_amplitude,
                    seed=rng,
                )
                for _ in channel_keys
            ]
        num_samples = min(len(disturbance) for _, disturbance in disturbances)
        t_time = disturbances[0][0][:num_samples]
        d_time = np.column_stack(
            [disturbance[:num_samples] for _, disturbance in disturbances]
        )

        # Simulate each plant in its own feedback loop with the same disturbance.
        full_response = zoh_forced_response(full_output, t_time, d_time.T)

        reduced_response = zoh_forced_response(reduced_output, t_time, d_time.T)

        n_axes = len(channel_keys)
        measured_displacements = np.asarray(full_response)[:n_axes, :].T
        reduced_displacements = np.asarray(reduced_response)[:n_axes, :].T
        reduced_currents = np.asarray(reduced_response)[n_axes:, :].T

        # Save the aligned channels of the complete record.
        for index, key in enumerate(channel_keys):
            measured = measured_displacements[:, index]
            predicted = reduced_displacements[:, index]
            fit["time"][key] = fit_percent(measured, predicted)
            time_data[key] = {
                "t_time": t_time,
                "d_time": d_time[:, index],
                "current_time": reduced_currents[:, index],
                "disp_time": measured,
                "model_output_time": predicted,
            }

    @staticmethod
    def _effective_open_loop_freq(closed_loop, controllers, omega, n_axes):
        """Return the effective open-loop FRF ``G_eff`` of each axis.

        ``closed_loop`` takes the sensor disturbances as inputs and returns the
        displacements followed by the currents. For axis ``i``, ``T_i = y_i / d_i``
        is the closed-loop FRF with the other disturbances set to zero, and
        ``G_eff_i = -T_i / (C_i (1 + T_i))`` is the open-loop response that
        ``"time"`` and ``"freq"`` identify.

        Parameters
        ----------
        closed_loop : control.StateSpace
            Closed loop returned by :meth:`_closed_loop_outputs`.
        controllers : list of control.StateSpace
            Controller of each axis.
        omega : numpy.ndarray
            Angular frequencies, in rad/s.
        n_axes : int
            Number of magnetic-bearing axes.

        Returns
        -------
        numpy.ndarray
            Complex ``G_eff`` with shape ``(n_axes, len(omega))``.
        """
        mag, phase, _ = ct.frequency_response(closed_loop, omega)
        closed_freq = np.asarray(mag) * np.exp(1j * np.asarray(phase))
        effective = np.empty((n_axes, omega.size), dtype=complex)
        for i in range(n_axes):
            effective[i] = _effective_open_loop_response(
                closed_freq[i, i, :], controllers[i], omega
            )
        return effective

    @staticmethod
    def _closed_loop_outputs(plant, controller):
        """Build a minimal, balanced closed loop with displacement and current outputs.

        The plant inputs (currents) and outputs (displacements) are both in
        the bearing's rotated v/w axes, as are the controllers. The input is
        a sensor disturbance ``d``, so the controller error is ``e = -(y + d)``,
        with ``u = C e`` and ``y = P u``. Solving this loop gives

            u = M (C_c x_c - D_c C_p x_p - D_c d),   M = (I + D_c D_p)^-1,

        and the states ``x = [x_c; x_p]`` are the controller states followed by
        the plant states. Each state appears once, so no plant copy is simulated.

        The plant and the controller are balanced before the loop is built, and
        the closed loop is balanced at the end. The balancing is a diagonal
        similarity, so the input-output map does not change, but it keeps the
        matrices exponentiated by :func:`zoh_forced_response` well scaled.

        The returned system stacks the displacement outputs ``y`` on top of
        the current outputs ``u``.
        """
        plant = _balanced_ss(plant)
        controller = _balanced_ss(controller)
        A_p, B_p, C_p, D_p = (
            np.asarray(M, dtype=float) for M in (plant.A, plant.B, plant.C, plant.D)
        )
        A_c, B_c, C_c, D_c = (
            np.asarray(M, dtype=float)
            for M in (controller.A, controller.B, controller.C, controller.D)
        )
        n_c, n_p = A_c.shape[0], A_p.shape[0]
        n_u = C_c.shape[0]

        # Output u as a function of the states x and of the disturbance d.
        M_inv = np.linalg.inv(np.eye(n_u) + D_c @ D_p)
        G_x = M_inv @ np.hstack((C_c, -D_c @ C_p))
        G_d = -M_inv @ D_c

        # State equations: x_c' takes e = -(y + d) and x_p' takes u.
        A_0 = np.block([[A_c, -B_c @ C_p], [np.zeros((n_p, n_c)), A_p]])
        E_u = np.vstack((-B_c @ D_p, B_p))
        E_d = np.vstack((-B_c, np.zeros((n_p, B_c.shape[1]))))
        A = A_0 + E_u @ G_x
        B = E_u @ G_d + E_d

        # Outputs: y = C_p x_p + D_p u, followed by u.
        C_y = np.hstack((np.zeros((C_p.shape[0], n_c)), C_p)) + D_p @ G_x
        C = np.vstack((C_y, G_x))
        D = np.vstack((D_p @ G_d, G_d))
        return _balanced_ss(ct.ss(A, B, C, D))

    def _run_amb_tf_data_driven_identification(self, method, **kwargs):
        """Run the data-driven identification of ``"time"`` or ``"freq"``.

        The parameters and the returned data are described in
        :meth:`ross.Rotor.run_amb_system_identification`.
        """
        settings = self._data_driven_settings(method, kwargs)
        identify_axis = (
            self._identify_axis_time if method == "time" else self._identify_axis_freq
        )
        models = kwargs["models"]
        time_data = kwargs["time_data"]
        fit = kwargs["fit"]
        frequency_data = kwargs["frequency_data"]

        ambs = get_ambs(self.rotor)
        for index in range(2 * len(ambs)):
            key = self._amb_axis_key(ambs, index)
            t, d, band = self._identification_disturbance(key, settings)
            record = identify_axis(index, t, d, band, ambs, settings)
            models[key] = record["model"]
            fit["time"][key] = record["fit_time"]
            fit["freq"][key] = record["fit_freq"]
            time_data[key] = record["time_data"]
            frequency_data[key] = record["frequency_data"]

    @staticmethod
    def _data_driven_settings(method, kwargs):
        """Collect the options shared by every direction of ``"time"`` or ``"freq"``.

        Parameters
        ----------
        method : str
            ``"time"`` or ``"freq"``.
        kwargs : dict
            Keyword arguments of :meth:`run_amb_system_identification`.

        Returns
        -------
        _DataDrivenSettings
            Options resolved from ``kwargs`` and from the defaults of the method.
        """
        is_time = method == "time"
        user_disturbances = kwargs.get("user_disturbances")
        if user_disturbances:
            dt = next(iter(user_disturbances.values()))[2]
        else:
            dt = kwargs.get("dt", 1e-4 if is_time else 1e-3)
        # Fast transitions keep the energy of the data in the chirp range.
        # One generator for the whole run, so every pseudo-random disturbance is
        # drawn in a fixed order from the same seed.
        rng = _make_rng(kwargs.get("seed", 0))
        prbs_kwargs = {
            "changing_time": kwargs.get("disturbance_changing_time", 0.02),
            "steady_time": kwargs.get("disturbance_steady_time", 0.1),
            "n_steps": kwargs.get("disturbance_n_steps", 60),
            "step_amplitude": kwargs.get("disturbance_step_amplitude", 10e-6),
            "seed": rng,
        }
        chirp_amplitude = kwargs.get("disturbance_chirp_amplitude", 10e-6)
        chirp_min_frequency = kwargs.get("disturbance_chirp_min_frequency", 1.0)
        chirp_max_frequency = kwargs.get("disturbance_chirp_max_frequency", 1000)
        duration = kwargs.get("disturbance_chirp_duration")
        time_chirp_duration = TIME_CHIRP_DURATION if duration is None else duration
        # With a user disturbance, the band is given explicitly or estimated per axis.
        band_explicit = (
            kwargs.get("disturbance_chirp_min_frequency") is not None
            and kwargs.get("disturbance_chirp_max_frequency") is not None
        )
        if is_time:
            ident_disturbance_kwargs = prbs_kwargs
            identify_kwargs = {
                "n_poles": kwargs["n_poles"],
                "n_zeros": kwargs["n_zeros"],
                **{name: kwargs[name] for name in TIME_TFEST_OPTIONS if name in kwargs},
            }
        else:
            ident_disturbance_kwargs = {
                "duration": duration,
                "amplitude": chirp_amplitude,
                "min_frequency": chirp_min_frequency,
                "max_frequency": chirp_max_frequency,
            }
            identify_kwargs = {
                "n_poles": kwargs["n_poles"],
                "n_zeros": kwargs["n_zeros"],
                **{name: kwargs[name] for name in TFEST_OPTIONS if name in kwargs},
            }
        return _DataDrivenSettings(
            method=method,
            dt=dt,
            speed=kwargs.get("speed", 0),
            num_modes=kwargs.get("num_modes", 10),
            ident_disturbance_kwargs=ident_disturbance_kwargs,
            prbs_kwargs=prbs_kwargs,
            identify_kwargs=identify_kwargs,
            chirp_amplitude=chirp_amplitude,
            chirp_min_frequency=chirp_min_frequency,
            chirp_max_frequency=chirp_max_frequency,
            time_chirp_duration=time_chirp_duration,
            band_explicit=band_explicit,
            band_threshold_db=kwargs.get("disturbance_band_threshold_db", -40.0),
            user_disturbances=user_disturbances,
        )

    def _identification_disturbance(self, key, settings):
        """Return the identification disturbance and its band for one direction.

        Returns
        -------
        tuple
            ``(t, d, band)``: the time vector, the disturbance and the frequency
            band, in Hz, that the fit covers.
        """
        if settings.user_disturbances:
            t, d, _ = settings.user_disturbances[key]
            return t, d, self._user_disturbance_band(key, t, d, settings)
        t, d = get_ident_disturbance(
            settings.dt, settings.method, **settings.ident_disturbance_kwargs
        )
        return t, d, (settings.chirp_min_frequency, settings.chirp_max_frequency)

    @staticmethod
    def _user_disturbance_band(key, t, d, settings):
        """Return the frequency band, in Hz, of a user disturbance.

        The band is the one given by the user or, if it is not given, the band
        estimated from the disturbance. For ``"time"``, an estimated band is
        restricted to the chirp range. A warning reports the band used and a band
        above the Nyquist frequency.
        """
        if settings.band_explicit:
            band = (settings.chirp_min_frequency, settings.chirp_max_frequency)
        else:
            band = estimate_excitation_band(t, d, settings.band_threshold_db)
            if settings.method == "time":
                # The FRF of "time" comes from the generated chirp, so the fit
                # stays inside the chirp range.
                band = (
                    max(band[0], settings.chirp_min_frequency),
                    min(band[1], settings.chirp_max_frequency),
                )
            if band[0] >= band[1]:
                raise ValueError(
                    f"The excitation band of '{key}' does not overlap the fit "
                    "range. Set 'disturbance_chirp_min_frequency' and "
                    "'disturbance_chirp_max_frequency'."
                )
            warn(
                f"Frequency band used for '{key}': {band[0]:g} Hz to "
                f"{band[1]:g} Hz (estimated, threshold "
                f"{settings.band_threshold_db:g} dB)."
            )
        nyquist = 0.5 / settings.dt
        if band[1] > nyquist:
            warn(
                f"The frequency band of '{key}' reaches {band[1]:g} Hz, "
                f"above the Nyquist frequency {nyquist:g} Hz."
            )
        return band

    def _simulate_record(self, index, t, d, settings):
        """Simulate one direction and return its current and displacement records.

        Returns
        -------
        tuple
            ``(current, disp)`` of the direction ``index``, over every sample of ``t``.
        """
        response = self._simulate_axis_disturbance(
            index, t, d, settings.speed, settings.num_modes
        )
        return response.I[:, index], response.v_amb[:, index]

    def _identify_axis_time(self, index, t, d, band, ambs, settings):
        """Identify one direction with ``"time"``.

        The whole record is fitted. The frequency response comes from a separate
        chirp, and is stored as the effective open-loop response ``G_eff`` of the
        direction.

        Returns
        -------
        dict
            Keys ``model``, ``fit_time``, ``fit_freq``, ``time_data`` and
            ``frequency_data``, as stored by
            :meth:`_run_amb_tf_data_driven_identification`.
        """
        amb = ambs[index // 2]
        current, disp = self._simulate_record(index, t, d, settings)
        system = SystemIdentification(
            i_ref=current, y_ref=disp, t_ref=t, d_ref=d, bearing=amb
        )
        model, fit_time, model_output = system.identify(
            method="time", **settings.identify_kwargs
        )

        chirp_time = np.arange(round(settings.time_chirp_duration / settings.dt))
        t_chirp = chirp_time * settings.dt
        d_chirp = settings.chirp_amplitude * chirp(
            t_chirp,
            f0=settings.chirp_min_frequency,
            f1=settings.chirp_max_frequency,
            t1=float(t_chirp[-1]),
            method="logarithmic",
            phi=-90,
        )
        current_chirp, disp_chirp = self._simulate_record(
            index, t_chirp, d_chirp, settings
        )
        f_t, _, _, closed_loop, _ = compute_freq_resp(t_chirp, disp_chirp, d_chirp)
        # Same band as "freq": outside the chirp band the response is only numerical
        # noise, so it is not stored.
        in_range = (f_t > 0) & (f_t >= band[0]) & (f_t <= band[1])
        f = f_t[in_range]
        freq = _effective_open_loop_response(
            closed_loop[in_range], amb.get_analog_controller(), 2 * np.pi * f
        )
        frequency_data, model_freq = self._frequency_data(
            t_chirp, d_chirp, current_chirp, disp_chirp, band, f, freq, model
        )
        # Every point of f lies in the band, so the whole curve is fitted.
        fit_freq = fit_percent(freq, model_freq)

        return {
            "model": model,
            "fit_time": fit_time,
            "fit_freq": fit_freq,
            "time_data": {
                "t_time": t,
                "d_time": d,
                "current_time": current,
                "disp_time": disp,
                "model_output_time": model_output,
            },
            "frequency_data": frequency_data,
        }

    def _identify_axis_freq(self, index, t, d, band, ambs, settings):
        """Identify one direction with ``"freq"`` and validate it in the time domain.

        The whole record is fitted, and the identification chirp gives the frequency
        data. The model is then checked with a PRBS disturbance, whose fitness is
        stored as the ``"time"`` fitness of the direction.

        Returns
        -------
        dict
            Keys ``model``, ``fit_time``, ``fit_freq``, ``time_data`` and
            ``frequency_data``, as stored by
            :meth:`_run_amb_tf_data_driven_identification`.
        """
        amb = ambs[index // 2]
        key = self._amb_axis_key(ambs, index)
        current, disp = self._simulate_record(index, t, d, settings)
        system = SystemIdentification(
            i_ref=current, y_ref=disp, t_ref=t, d_ref=d, bearing=amb
        )
        identify_kwargs = {
            **settings.identify_kwargs,
            "min_frequency": band[0],
            "max_frequency": band[1],
        }
        model, fit_freq, _ = system.identify(method="freq", **identify_kwargs)

        f = system.freq_data["f"]
        freq = system.freq_data["open_loop_freq"]
        frequency_data, _ = self._frequency_data(
            t, d, current, disp, band, f, freq, model
        )

        # Validate the model in the time domain with another disturbance.
        t_val, d_val = get_prbs_ident_disturbance(settings.dt, **settings.prbs_kwargs)
        current_val, disp_val = self._simulate_record(index, t_val, d_val, settings)
        model_output_val = system.simulate_closed_loop(model, t_val, d_val)
        fit_time = fit_percent(disp_val, model_output_val)
        warn(f"Time-domain validation (PRBS) of {key}: fitness = {fit_time:.4f}")

        return {
            "model": model,
            "fit_time": fit_time,
            "fit_freq": fit_freq,
            "time_data": {
                "t_time": t_val,
                "d_time": d_val,
                "current_time": current_val,
                "disp_time": disp_val,
                "model_output_time": model_output_val,
            },
            "frequency_data": frequency_data,
        }

    @staticmethod
    def _frequency_data(t, d, current, disp, band, f, freq, model):
        """Return the ``frequency_data`` entry of one direction and the model FRF.

        Parameters
        ----------
        t, d, current, disp : numpy.ndarray
            Time, disturbance, current and displacement of the record that gives the
            frequency data.
        band : tuple of float
            Frequency band, in Hz, of the fit.
        f : numpy.ndarray
            Frequencies, in Hz, of the frequency data.
        freq : numpy.ndarray
            Complex effective open-loop response ``G_eff`` at ``f``.
        model : control.TransferFunction
            Identified model of the direction.

        Returns
        -------
        tuple
            The dictionary stored in ``frequency_data`` and the complex response of
            ``model`` at ``f``.
        """
        model_magnitude, model_phase, _ = ct.frequency_response(model, 2 * np.pi * f)
        model_freq = np.squeeze(model_magnitude * np.exp(1j * model_phase))
        abs_freq, phase_freq = compute_abs_phase(freq)
        data = {
            "t_freq": t,
            "d_freq": d,
            "current_freq": current,
            "disp_freq": disp,
            "f": f,
            "abs_freq": abs_freq,
            "phase_freq": phase_freq,
            "freq": freq,
            "model_magnitude": np.squeeze(model_magnitude),
            "model_phase": np.squeeze(model_phase),
            "fit_band": band,
        }
        return data, model_freq

    def _simulate_axis_disturbance(self, axis, t, d, speed, num_modes):
        """Simulate the rotor with a sensor disturbance applied to a single axis."""
        disturbance = np.zeros((t.size, 2 * len(get_ambs(self.rotor))))
        disturbance[:, axis] = d
        return self.rotor.run_time_response(
            speed,
            np.zeros((t.size, self.rotor.ndof)),
            t,
            disturbance=disturbance,
            weight=False,
            num_modes=num_modes,
        )

    @staticmethod
    def _amb_axis_key(ambs, index):
        """Return the existing direction key for a magnetic-bearing axis."""
        amb = ambs[index // 2]
        axis = "v" if index % 2 else "w"
        return f"{amb.tag} - {axis}"
