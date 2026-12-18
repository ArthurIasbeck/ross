from copy import deepcopy
from warnings import warn

import numpy as np
import control as ct
from scipy.signal import chirp

from ross.bearings.magnetic.amb_utils import get_ambs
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
# was chosen empirically (see plan section 11).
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

# Sampling interval, in seconds, for which the "time" method was calibrated. Larger
# steps trigger a warning when a user disturbance is given.
TIME_METHOD_MAX_DT = 1e-4


class AmbSystemIdentification:
    """Coordinate transfer-function identification for magnetic bearings.

    This class groups the data-driven identification and Hankel model
    reduction workflows used to obtain one model for each orthogonal direction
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
        fits = {}
        fit = {"time": {}, "freq": {}}
        time_data = {}
        frequency_data = {}
        frequency_response = {}
        channel_names = None

        if method in ["time", "freq"]:
            data_driven_kwargs = {
                **kwargs,
                "method": method,
                "models": models,
                "time_data": time_data,
                "fit": fit,
                "frequency_data": frequency_data,
                "frequency_response": frequency_response,
                "user_disturbances": user_disturbances,
            }
            self._run_amb_tf_data_driven_identification(**data_driven_kwargs)

        elif method == "reduce":
            reduction_kwargs = {
                **kwargs,
                "models": models,
                "fits": fits,
                "fit": fit,
                "time_data": time_data,
                "frequency_data": frequency_data,
                "frequency_response": frequency_response,
                "user_disturbances": user_disturbances,
            }
            self._run_amb_tf_reduction_identification(**reduction_kwargs)
            fits.update(fit["freq"])

            ambs = get_ambs(self.rotor)
            channel_names = [
                f"{amb.tag} - {axis}"
                for amb in ambs
                for axis in ("Current v", "Current w")
            ]

        return AmbSystemIdentificationResult(
            models=models,
            fits=fits,
            fit=fit,
            method=method,
            channel_names=channel_names,
            time_data=time_data,
            frequency_data=frequency_data,
            frequency_response=frequency_response,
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

        if user_signal and method == "freq":
            # The identification chirp of "freq" comes from the user's time vector. The
            # validation chirp of "time" is still generated, so its check remains.
            return
        duration = kwargs.get("disturbance_chirp_duration")
        if duration is None:
            duration = TIME_CHIRP_DURATION
        time_to_converge = kwargs.get("time_to_converge", 1.0)
        if time_to_converge is not None and duration <= time_to_converge:
            raise ValueError(
                "'disturbance_chirp_duration' must be greater than 'time_to_converge'."
            )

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
        time_to_converge = kwargs.get("time_to_converge", 1.0)
        if time_to_converge is not None and any(
            not np.any(t >= time_to_converge) for t, _, _ in resolved.values()
        ):
            raise ValueError(
                "'disturbance_signal' has no samples at or after 'time_to_converge'."
            )
        if method == "time" and max(steps) > TIME_METHOD_MAX_DT * (1 + 1e-6):
            warn(
                f"The sampling interval {max(steps):g} s is larger than "
                f"{TIME_METHOD_MAX_DT:g} s, the value for which method='time' was "
                "calibrated. The result may be less accurate."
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
        time_to_converge : float or None, optional
            Samples before this time are discarded. Use ``None`` to keep all
            samples. Default is 1.0.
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
        frequency_response : dict
            Dictionary to receive the open-loop input/output frequency responses
            of the full model.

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
        >>> frequency_response = {}
        >>> fit = {"time": {}, "freq": {}}
        >>> identification._run_amb_tf_reduction_identification(
        ...     num_modes=10,
        ...     speed=600.0,
        ...     models=models,
        ...     time_data=time_data,
        ...     fit=fit,
        ...     frequency_data=frequency_data,
        ...     frequency_response=frequency_response,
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
        time_to_converge = kwargs.get("time_to_converge", 1.0)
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
        frequency_response = kwargs["frequency_response"]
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

        # Evaluate the full model over the requested logarithmic frequency range.
        omega = np.logspace(np.log10(omega_min), np.log10(omega_max), num_freqs)
        original_mag, original_phase, _ = ct.frequency_response(original_model, omega)

        # Reconstruct the complex open-loop FRF and normalize the SISO shape to MIMO axes.
        original_fr = np.squeeze(original_mag * np.exp(1j * original_phase))
        if original_fr.ndim == 1:
            original_fr = original_fr[None, None, :]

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
        effective_fr = self._effective_open_loop_fr(
            full_output, controllers, omega, n_axes
        )
        reduced_effective_fr = self._effective_open_loop_fr(
            reduced_output, controllers, omega, n_axes
        )

        # Group every original-model response by input, including all outputs.
        for input_index, input_key in enumerate(channel_keys):
            output_responses = {}
            for output_index, output_key in enumerate(channel_keys):
                magnitude = np.asarray(original_mag)[output_index, input_index, :]
                phase = np.asarray(original_phase)[output_index, input_index, :]
                response = original_fr[output_index, input_index, :]
                output_responses[output_key] = {
                    "f": frequency_hz,
                    "abs_fr": magnitude,
                    "phase_fr": phase,
                    "fr": response,
                }

                # Compare only aligned input/output channels for the summary plot.
                if output_index == input_index:
                    measured_fr = effective_fr[input_index]
                    model_fr = reduced_effective_fr[input_index]
                    fit_freq = self._frequency_response_fitness(measured_fr, model_fr)

                    # Match the data-driven frequency plot's measured/model fields.
                    fit["freq"][input_key] = fit_freq
                    abs_fr, phase_fr = compute_abs_phase(measured_fr)
                    model_abs_fr, model_phase_fr = compute_abs_phase(model_fr)
                    frequency_data[input_key] = {
                        "f": frequency_hz,
                        "abs_fr": abs_fr,
                        "phase_fr": phase_fr,
                        "fr": measured_fr,
                        "model_magnitude": model_abs_fr,
                        "model_phase": model_phase_fr,
                    }

            frequency_response[input_key] = {"outputs": output_responses}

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
        t_ident = disturbances[0][0][:num_samples]
        d_ident = np.column_stack(
            [disturbance[:num_samples] for _, disturbance in disturbances]
        )

        # Simulate each plant in its own feedback loop with the same disturbance.
        full_response = zoh_forced_response(full_output, t_ident, d_ident.T)

        reduced_response = zoh_forced_response(reduced_output, t_ident, d_ident.T)

        n_axes = len(channel_keys)
        measured_displacements = np.asarray(full_response)[:n_axes, :].T
        reduced_displacements = np.asarray(reduced_response)[:n_axes, :].T
        reduced_currents = np.asarray(reduced_response)[n_axes:, :].T

        # Discard the initial transient when requested and save aligned channels.
        keep = (
            np.ones(t_ident.size, dtype=bool)
            if time_to_converge is None
            else t_ident >= time_to_converge
        )
        t_ident = t_ident[keep]
        d_ident = d_ident[keep, :]
        measured_displacements = measured_displacements[keep, :]
        reduced_displacements = reduced_displacements[keep, :]
        reduced_currents = reduced_currents[keep, :]

        for index, key in enumerate(channel_keys):
            measured = measured_displacements[:, index]
            predicted = reduced_displacements[:, index]
            fit["time"][key] = self._frequency_response_fitness(measured, predicted)
            time_data[key] = {
                "t_ident": t_ident,
                "d_ident": d_ident[:, index],
                "current_ident": reduced_currents[:, index],
                "disp_ident": measured,
                "model_output_ident": predicted,
            }

    @staticmethod
    def _effective_open_loop_fr(closed_loop, controllers, omega, n_axes):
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
        closed_fr = np.asarray(mag) * np.exp(1j * np.asarray(phase))
        effective = np.empty((n_axes, omega.size), dtype=complex)
        for i in range(n_axes):
            ctrl_mag, ctrl_phase, _ = ct.frequency_response(controllers[i], omega)
            controller_fr = np.squeeze(ctrl_mag * np.exp(1j * ctrl_phase))
            T = closed_fr[i, i, :]
            effective[i] = -T / (controller_fr * (1 + T))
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

    # TODO: Reduzir a complexidade cognitiva desse método
    def _run_amb_tf_data_driven_identification(self, method, **kwargs):
        """Run the data-driven identification of ``"time"`` or ``"freq"``.

        The parameters and the returned data are described in
        :meth:`ross.Rotor.run_amb_system_identification`.
        """
        is_time = method == "time"
        is_freq = method == "freq"
        user_disturbances = kwargs.get("user_disturbances")
        if user_disturbances:
            dt = next(iter(user_disturbances.values()))[2]
        else:
            dt = kwargs.get("dt", 1e-4 if is_time else 1e-3)
        speed = kwargs.get("speed", 0)
        time_to_converge = kwargs.get("time_to_converge", 1.0)
        num_modes = kwargs.get("num_modes", 10)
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
        disturbance_chirp_amplitude = kwargs.get("disturbance_chirp_amplitude", 10e-6)
        disturbance_chirp_min_frequency = kwargs.get(
            "disturbance_chirp_min_frequency", 1.0
        )
        disturbance_chirp_max_frequency = kwargs.get(
            "disturbance_chirp_max_frequency", 1000
        )
        # With a user disturbance, the band is given explicitly or estimated per axis.
        band_explicit = (
            kwargs.get("disturbance_chirp_min_frequency") is not None
            and kwargs.get("disturbance_chirp_max_frequency") is not None
        )
        band_threshold_db = kwargs.get("disturbance_band_threshold_db", -40.0)
        if is_time:
            ident_disturbance_kwargs = prbs_kwargs
            identify_kwargs = {
                "n_poles": kwargs["n_poles"],
                "n_zeros": kwargs["n_zeros"],
                **{name: kwargs[name] for name in TIME_TFEST_OPTIONS if name in kwargs},
            }
        elif is_freq:
            ident_disturbance_kwargs = {
                "duration": kwargs.get("disturbance_chirp_duration"),
                "amplitude": disturbance_chirp_amplitude,
                "min_frequency": disturbance_chirp_min_frequency,
                "max_frequency": disturbance_chirp_max_frequency,
            }
            identify_kwargs = {
                "n_poles": kwargs["n_poles"],
                "n_zeros": kwargs["n_zeros"],
                "min_frequency": disturbance_chirp_min_frequency,
                "max_frequency": disturbance_chirp_max_frequency,
                **{name: kwargs[name] for name in TFEST_OPTIONS if name in kwargs},
            }
        models = kwargs["models"]
        time_data = kwargs["time_data"]
        fit = kwargs["fit"]
        frequency_data = kwargs["frequency_data"]
        frequency_response = kwargs.setdefault("frequency_response", {})

        ambs = get_ambs(self.rotor)
        n_ambs = len(ambs)
        n_axes = 2 * n_ambs

        time_chirp_duration = kwargs.get("disturbance_chirp_duration")
        if time_chirp_duration is None:
            time_chirp_duration = TIME_CHIRP_DURATION
        chirp_time = np.arange(round(time_chirp_duration / dt)) * dt

        for i in range(n_axes):
            key = self._amb_axis_key(ambs, i)
            if user_disturbances:
                # The user's disturbance replaces the generated identification signal.
                t_ident, d_ident, _ = user_disturbances[key]
                if band_explicit:
                    band = (
                        disturbance_chirp_min_frequency,
                        disturbance_chirp_max_frequency,
                    )
                else:
                    band = estimate_excitation_band(t_ident, d_ident, band_threshold_db)
                    if is_time:
                        # The FRF of "time" comes from the generated chirp, so the fit
                        # stays inside the chirp range.
                        band = (
                            max(band[0], disturbance_chirp_min_frequency),
                            min(band[1], disturbance_chirp_max_frequency),
                        )
                    if band[0] >= band[1]:
                        raise ValueError(
                            f"The excitation band of '{key}' does not overlap the fit "
                            "range. Set 'disturbance_chirp_min_frequency' and "
                            "'disturbance_chirp_max_frequency'."
                        )
                    warn(
                        f"Frequency band used for '{key}': {band[0]:g} Hz to "
                        f"{band[1]:g} Hz (estimated, threshold {band_threshold_db:g} dB)."
                    )
                if band[1] > 0.5 / dt:
                    warn(
                        f"The frequency band of '{key}' reaches {band[1]:g} Hz, "
                        f"above the Nyquist frequency {0.5 / dt:g} Hz."
                    )
            else:
                # Compute the disturbance used to determine the time response for identification.
                t_ident, d_ident = get_ident_disturbance(
                    dt, method, **ident_disturbance_kwargs
                )
                band = (
                    disturbance_chirp_min_frequency,
                    disturbance_chirp_max_frequency,
                )
            if is_freq:
                identify_kwargs_axis = {
                    **identify_kwargs,
                    "min_frequency": band[0],
                    "max_frequency": band[1],
                }
            else:
                identify_kwargs_axis = identify_kwargs
            t_fr = chirp_time.copy() if is_time else t_ident.copy()

            # Determine the time response for identification.
            response_ident = self._simulate_axis_disturbance(
                i, t_ident, d_ident, speed, num_modes
            )
            if is_time:
                # A zero initial state is assumed, so the complete record is fitted.
                current_ident = response_ident.I[:, i]
                disp_ident = response_ident.v_amb[:, i]
            else:
                t_ident, d_ident, current_ident, displacements_ident = self._trim(
                    time_to_converge,
                    t_ident,
                    d_ident,
                    response_ident.I[:, i],
                    response_ident.v_amb,
                )
                disp_ident = displacements_ident[:, i]

            # Identify the model.
            amb_system_identification = SystemIdentification(
                i_ref=current_ident,
                y_ref=disp_ident,
                t_ref=t_ident,
                d_ref=d_ident,
                bearing=ambs[i // 2],
            )
            model, fit_identify, model_output_ident = (
                amb_system_identification.identify(
                    method=method, **identify_kwargs_axis
                )
            )

            if is_time:
                # The samples before time_to_converge are cut after the fit.
                (
                    t_ident,
                    d_ident,
                    current_ident,
                    disp_ident,
                    model_output_ident,
                ) = self._trim(
                    time_to_converge,
                    t_ident,
                    d_ident,
                    current_ident,
                    disp_ident,
                    model_output_ident,
                )
                if t_ident.size == 0:
                    raise ValueError(
                        "'time_to_converge' removes all the identification samples."
                    )
                fit_time = self._frequency_response_fitness(
                    disp_ident, model_output_ident
                )

            if is_freq:
                # The identification experiment is already a chirp, so it also
                # provides the frequency-domain data.
                t_fr, d_fr = t_ident, d_ident
                current_fr, displacements_fr = current_ident, displacements_ident

                # Validate the model in the time domain with another disturbance.
                t_val, d_val = get_prbs_ident_disturbance(dt, **prbs_kwargs)
                response_val = self._simulate_axis_disturbance(
                    i, t_val, d_val, speed, num_modes
                )
                # Trim only after simulating the model, so that the rotor and the
                # model start from the same initial condition.
                model_output_val = amb_system_identification.simulate_closed_loop(
                    model, t_val, d_val
                )
                (
                    t_ident,
                    d_ident,
                    current_ident,
                    disp_ident,
                    model_output_ident,
                ) = self._trim(
                    time_to_converge,
                    t_val,
                    d_val,
                    response_val.I[:, i],
                    response_val.v_amb[:, i],
                    model_output_val,
                )
                if t_ident.size == 0:
                    raise ValueError(
                        "The validation disturbance is shorter than "
                        "'time_to_converge'. Increase 'disturbance_n_steps' or "
                        "'disturbance_steady_time'."
                    )
                fit_time = self._frequency_response_fitness(
                    disp_ident, model_output_ident
                )
                print(
                    f"Time-domain validation (PRBS) of {key}: "
                    f"fitness = {fit_time:.4f}"
                )
            else:
                # Compute the disturbance used to determine the time response for the frequency response.
                d_fr = disturbance_chirp_amplitude * chirp(
                    t_fr,
                    f0=disturbance_chirp_min_frequency,
                    f1=disturbance_chirp_max_frequency,
                    t1=float(t_fr[-1]),
                    method="logarithmic",
                    phi=-90,
                )
                response_fr = self._simulate_axis_disturbance(
                    i, t_fr, d_fr, speed, num_modes
                )
                t_fr, d_fr, current_fr, displacements_fr = self._trim(
                    time_to_converge,
                    t_fr,
                    d_fr,
                    response_fr.I[:, i],
                    response_fr.v_amb,
                )

            output_frequency_responses = {}
            for output_index in range(n_axes):
                output_key = self._amb_axis_key(ambs, output_index)
                disp_fr_output = displacements_fr[:, output_index]
                f_output, abs_output, phase_output, fr_output, _ = compute_freq_resp(
                    t_fr, disp_fr_output, current_fr
                )
                output_frequency_responses[output_key] = {
                    "f": f_output,
                    "abs_fr": abs_output,
                    "phase_fr": phase_output,
                    "fr": fr_output,
                }

            disp_fr = displacements_fr[:, i]
            if is_freq:
                # The measured curve is the open-loop response G_eff that the
                # fit used, within the chirp band. It is not Y/I.
                f = amb_system_identification.freq_data["f"]
                fr = amb_system_identification.freq_data["open_loop_fr"]
                abs_fr, phase_fr = compute_abs_phase(fr)
                fit_freq = fit_identify
            else:
                # Same path as "freq": the closed-loop response T = Y / D to the
                # chirp, converted to the open-loop plant G = -T / (C (1 + T)).
                f_t, _, _, T_fr, _ = compute_freq_resp(t_fr, disp_fr, d_fr)
                # Same band as "freq": outside the chirp band the response is only
                # numerical noise, so it is not stored.
                in_range = (f_t > 0) & (f_t >= band[0]) & (f_t <= band[1])
                f = f_t[in_range]
                T_fr = T_fr[in_range]
                ctrl_mag, ctrl_phase, _ = ct.frequency_response(
                    ambs[i // 2].get_analog_controller(), 2 * np.pi * f
                )
                controller_fr = np.atleast_1d(
                    np.squeeze(ctrl_mag * np.exp(1j * ctrl_phase))
                )
                fr = -T_fr / (controller_fr * (1 + T_fr))
                abs_fr, phase_fr = compute_abs_phase(fr)

            model_magnitude, model_phase, _ = ct.frequency_response(
                model, 2 * np.pi * f
            )
            model_fr = np.squeeze(model_magnitude * np.exp(1j * model_phase))
            if not is_freq:
                # For "time", the response outside the chirp range is only noise.
                fit_range = (f >= band[0]) & (f <= band[1])
                fit_freq = self._frequency_response_fitness(
                    fr[fit_range], model_fr[fit_range]
                )

            # Store the computed data.
            key = self._amb_axis_key(ambs, i)
            models[key] = model
            fit["time"][key] = fit_time
            fit["freq"][key] = fit_freq
            time_data[key] = {
                "t_ident": t_ident,
                "d_ident": d_ident,
                "current_ident": current_ident,
                "disp_ident": disp_ident,
                "model_output_ident": model_output_ident,
            }
            frequency_data[key] = {
                "t_fr": t_fr,
                "d_fr": d_fr,
                "current_fr": current_fr,
                "disp_fr": disp_fr,
                "f": f,
                "abs_fr": abs_fr,
                "phase_fr": phase_fr,
                "fr": fr,
                "model_magnitude": np.squeeze(model_magnitude),
                "model_phase": np.squeeze(model_phase),
            }
            if user_disturbances:
                frequency_data[key]["fit_band"] = band
            frequency_response[key] = {"outputs": output_frequency_responses}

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
    def _trim(time_to_converge, t, *signals):
        """Discard the samples before ``time_to_converge``, if it is not None."""
        if time_to_converge is None:
            return (t, *signals)
        keep = t >= time_to_converge
        return (t[keep], *(signal[keep] for signal in signals))

    @staticmethod
    def _amb_axis_key(ambs, index):
        """Return the existing direction key for a magnetic-bearing axis."""
        amb = ambs[index // 2]
        axis = "v" if index % 2 else "w"
        return f"{amb.tag} - {axis}"

    @staticmethod
    def _frequency_response_fitness(reference, prediction):
        """Calculate frequency-domain fitness for complex FRF values."""
        reference = np.asarray(reference)
        prediction = np.asarray(prediction)
        reference_norm = np.linalg.norm(reference - np.mean(reference))
        if reference_norm == 0:
            return 0.0
        return float(
            100 * (1 - np.linalg.norm(reference - prediction) / reference_norm)
        )
