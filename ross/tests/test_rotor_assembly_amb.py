import numpy as np
import pytest
import control as ct
from numpy.testing import assert_allclose, assert_equal

from ross import (
    AmbSystemIdentificationResult,
    MagneticBearingElement,
    SensitivityResults,
)
from ross.bearings.magnetic.amb_models import (
    rotor_example_amb_simple,
    rotor_example_amb_general_controllers,
)
from ross.bearings.magnetic.amb_system_identification import (
    AmbSystemIdentification,
)
from ross.bearings.magnetic.system_identification import SystemIdentification
from ross.probe import Probe
from ross.units import Q_


def test_system_identification_fitness_uses_vector_norm():
    y_ref = np.array([1.0, 2.0, 4.0])
    y_pred = np.array([1.0, 3.0, 2.0])
    identification = SystemIdentification(np.zeros(3), y_ref, np.arange(3.0))

    expected = 100 * (
        1 - np.linalg.norm(y_ref - y_pred) / np.linalg.norm(y_ref - y_ref.mean())
    )

    assert_allclose(identification._fitness(y_pred), expected)


def test_system_identification_fitness_perfect_prediction_is_100():
    y_ref = np.array([1.0, 2.0, 4.0])
    identification = SystemIdentification(np.zeros(3), y_ref, np.arange(3.0))

    assert identification._fitness(y_ref) == 100.0


def test_system_identification_fitness_constant_reference_is_zero():
    identification = SystemIdentification(np.zeros(3), np.ones(3), np.arange(3.0))

    assert identification._fitness(np.zeros(3)) == 0.0


def test_amb_frequency_response_fitness_uses_complex_vector_norm():
    reference = np.array([1 + 1j, 2 + 3j, 4 - 2j])
    prediction = np.array([1 + 2j, 2 + 2j, 3 - 1j])
    expected = 100 * (
        1
        - np.linalg.norm(reference - prediction)
        / np.linalg.norm(reference - reference.mean())
    )

    assert_allclose(
        AmbSystemIdentification._frequency_response_fitness(reference, prediction),
        expected,
    )
    assert (
        AmbSystemIdentification._frequency_response_fitness(
            np.ones(3, dtype=complex), np.zeros(3, dtype=complex)
        )
        == 0.0
    )


def test_system_identification_identify_propagates_model_and_fitness(monkeypatch):
    identification = SystemIdentification(np.zeros(3), np.ones(3), np.arange(3.0))
    expected = (object(), 42.0, np.ones(3))
    monkeypatch.setattr(identification, "_identify_time", lambda: expected)

    assert identification.identify(method="time") == expected


def test_run_time_response_amb_values():
    rotor = rotor_example_amb_simple()
    t = np.arange(0, 2, 1e-6)
    F = np.zeros((len(t), rotor.ndof))
    speed = 0

    response = rotor.run_time_response(speed=speed, F=F, t=t, weight=True)

    expected_yout = np.array(
        [
            0.00000000e00,
            -1.35870226e-08,
            -5.43468162e-08,
            -1.22276734e-07,
            -2.17373160e-07,
            -3.39631510e-07,
            -4.89046215e-07,
            -6.65610691e-07,
            -8.69317307e-07,
            -1.10015734e-06,
        ]
    )

    expected_x_amb_0 = np.array(
        [
            0.00000000e00,
            2.52056841e-28,
            1.53697973e-27,
            4.36834784e-27,
            1.00165154e-26,
            2.31173210e-26,
            4.06316599e-26,
            5.63156133e-26,
            9.05077127e-26,
            1.14879669e-25,
        ]
    )

    expected_v_amb_0 = np.array(
        [
            0.00000000e00,
            -3.46710962e-12,
            -1.38683907e-11,
            -3.12037695e-11,
            -5.54731702e-11,
            -8.66765149e-11,
            -1.24813724e-10,
            -1.69884714e-10,
            -2.21889403e-10,
            -2.80827704e-10,
        ]
    )

    expected_F_y_amb_0 = np.array(
        [
            0.00000000e00,
            2.29979284e-06,
            9.19913968e-06,
            2.06979917e-05,
            3.67962986e-05,
            5.74940088e-05,
            8.27910692e-05,
            1.12687425e-04,
            1.47183022e-04,
            1.86277802e-04,
        ]
    )

    expected_F_v_amb_0 = np.array(
        [
            0.00000000e00,
            1.62619911e-06,
            6.50477405e-06,
            1.46356903e-05,
            2.60189123e-05,
            4.06544035e-05,
            5.85421265e-05,
            7.96820427e-05,
            1.04074113e-04,
            1.31718297e-04,
        ]
    )

    expected_I_v_amb_0 = np.array(
        [
            0.00000000e00,
            3.46710617e-07,
            1.38683769e-06,
            3.12037386e-06,
            5.54731155e-06,
            8.66764297e-06,
            1.24813601e-05,
            1.69884548e-05,
            2.21889187e-05,
            2.80827432e-05,
        ]
    )

    x_amb_0 = response.xout[0][:10, 0]
    v_amb_0 = response.xout[1][:10, 0]
    F_y_amb_0 = response.xout[2][:10, 1]
    F_v_amb_0 = response.xout[3][:10, 0]
    I_v_amb_0 = response.xout[4][:10, 0]
    yout = response.yout[:10, 5 * 6 + 1]

    assert_allclose(yout, expected_yout, atol=1e-5)
    assert_allclose(x_amb_0, expected_x_amb_0, atol=1e-5)
    assert_allclose(v_amb_0, expected_v_amb_0, atol=1e-5)
    assert_allclose(F_y_amb_0, expected_F_y_amb_0, atol=1e-5)
    assert_allclose(F_v_amb_0, expected_F_v_amb_0, atol=1e-5)
    assert_allclose(I_v_amb_0, expected_I_v_amb_0, atol=1e-5)

    fig1 = response.plot_amb_disps(axes=0)
    assert fig1 is not None

    fig2 = response.plot_amb_disps(axes=1)
    assert fig2 is not None

    fig3 = response.plot_amb_currents()
    assert fig3 is not None

    fig4 = response.plot_amb_forces(axes=0)
    assert fig4 is not None

    fig5 = response.plot_amb_forces(axes=1)
    assert fig5 is not None

    probe_disk_y = Probe(node=5, angle=Q_(90, "deg"), tag="Node 5 - Y")
    fig6 = response.plot_1d(probe=[probe_disk_y])
    assert fig6 is not None


def test_amb_controller():
    # Test for the magnetic_bearing_controller method.

    rot_speed = 1200
    dt = 0.001
    t = np.arange(0.0, 500 * dt, dt)
    unbalance_node = 27
    probe_node = 12

    rotor = rotor_example_amb_general_controllers()
    n = len(t)
    F = np.zeros((n, rotor.ndof))
    m_u = 0.010  # kg
    ex = 0.002  # m
    F0 = m_u * ex * rot_speed**2
    F[:, rotor.number_dof * unbalance_node + 0] = F0 * np.sin(rot_speed * t)
    F[:, rotor.number_dof * unbalance_node + 1] = F0 * np.cos(rot_speed * t)

    response = rotor.run_time_response(rot_speed, F, t, method="newmark")

    response_x = response.yout[:, rotor.number_dof * probe_node + 0]
    response_y = response.yout[:, rotor.number_dof * probe_node + 1]

    mse_x = 1 / n * np.sum(response_x**2)
    mse_y = 1 / n * np.sum(response_y**2)

    assert_allclose(mse_x, np.array(9.228097168398774e-10), rtol=1e-6, atol=1e-6)
    assert_allclose(mse_y, np.array(2.2135792430227363e-10), rtol=1e-6, atol=1e-6)


def test_amb_generic_controller():
    kp = 100.0
    ki = 0
    kd = 10.0
    n_f = 10_000

    s = MagneticBearingElement.s
    pid_controller = kp + ki / s + kd * s * (1 / (1 + (1 / n_f) * s))

    k_lead = 1
    T_lead = 0.5
    alpha_lead = 0.1
    lead_controller = k_lead * (T_lead * s + 1) / (alpha_lead * T_lead * s + 1)

    controller_transfer_function = pid_controller * lead_controller

    rot_speed = 1200
    dt = 0.001
    t = np.arange(0.0, 500 * dt, dt)
    unbalance_node = 27
    probe_node = 12

    rotor = rotor_example_amb_general_controllers(controller_transfer_function)
    n = len(t)
    F = np.zeros((n, rotor.ndof))
    m_u = 0.010  # kg
    ex = 0.002  # m
    F0 = m_u * ex * rot_speed**2
    F[:, rotor.number_dof * unbalance_node + 0] = F0 * np.sin(rot_speed * t)
    F[:, rotor.number_dof * unbalance_node + 1] = F0 * np.cos(rot_speed * t)

    response = rotor.run_time_response(rot_speed, F, t, method="newmark")

    response_x = response.yout[:, rotor.number_dof * probe_node + 0]
    response_y = response.yout[:, rotor.number_dof * probe_node + 1]

    mse_x = 1 / n * np.sum(response_x**2)
    mse_y = 1 / n * np.sum(response_y**2)

    assert_allclose(mse_x, np.array(7.934767106972457e-11), rtol=1e-6, atol=1e-6)
    assert_allclose(mse_y, np.array(3.6781959914042914e-11), rtol=1e-6, atol=1e-6)


def test_run_amb_sensitivity():
    """
    Tests the run_amb_sensitivity method for correctness of outputs and handling of various scenarios.
    """
    EXPECTED_SENSITIVITY_RESULTS = {
        "max_abs": {
            "Magnetic Bearing 0": {"x": 0.9915881235, "y": 0.9915881235},
            "Magnetic Bearing 1": {"x": 0.9880851953, "y": 0.9880851953},
        },
        "abs_slice": {
            "Magnetic Bearing 0": {
                "x": np.array(
                    [0.99158812, 0.99156866, 0.99153061, 0.99147841, 0.99142154]
                ),
                "y": np.array(
                    [0.99158812, 0.99156866, 0.99153061, 0.99147841, 0.99142154]
                ),
            },
            "Magnetic Bearing 1": {
                "x": np.array(
                    [0.9880852, 0.98805746, 0.98800146, 0.98792434, 0.98784035]
                ),
                "y": np.array(
                    [0.9880852, 0.98805746, 0.98800146, 0.98792434, 0.98784035]
                ),
            },
        },
        "phase_slice": {
            "Magnetic Bearing 0": {
                "x": np.array(
                    [
                        0.00000000e00,
                        8.77852477e-05,
                        1.59040274e-04,
                        2.11855244e-04,
                        2.44736262e-04,
                    ]
                ),
                "y": np.array(
                    [
                        0.00000000e00,
                        8.77852477e-05,
                        1.59040274e-04,
                        2.11855244e-04,
                        2.44736262e-04,
                    ]
                ),
            },
            "Magnetic Bearing 1": {
                "x": np.array(
                    [
                        0.00000000e00,
                        1.29420004e-04,
                        2.35610181e-04,
                        3.14075980e-04,
                        3.62979207e-04,
                    ]
                ),
                "y": np.array(
                    [
                        0.00000000e00,
                        1.29420004e-04,
                        2.35610181e-04,
                        3.14075980e-04,
                        3.62979207e-04,
                    ]
                ),
            },
        },
        "dofs": {
            "Magnetic Bearing 0": {"x": 72, "y": 73},
            "Magnetic Bearing 1": {"x": 258, "y": 259},
        },
        "time_results_slice": {
            "t": np.array([0.0, 0.0001, 0.0002, 0.0003, 0.0004]),
            "excitation": np.array(
                [
                    0.00000000e00,
                    6.67703996e-12,
                    1.42083014e-11,
                    2.27030685e-11,
                    3.22846065e-11,
                ]
            ),
            "disturbed": np.array(
                [
                    0.00000000e00,
                    6.67703996e-12,
                    1.42060807e-11,
                    2.26922938e-11,
                    3.22559336e-11,
                ]
            ),
            "sensor": np.array(
                [
                    0.00000000e00,
                    0.00000000e00,
                    -2.22067882e-15,
                    -1.07746729e-14,
                    -2.86728919e-14,
                ]
            ),
        },
        "frequencies_slice": np.array([0.0, 100.0, 200.0, 300.0, 400.0]),
    }

    r_tol = 0
    a_tol = 1e-8

    # Setup - run the analysis
    rotor = rotor_example_amb_general_controllers()
    results = rotor.run_amb_sensitivity(
        speed=0,
        t_max=1e-2,
        dt=1e-4,
        disturbance_amplitude=10e-6,
        disturbance_min_frequency=0.001,
        disturbance_max_frequency=150,
    )

    # Scenario 1: Default run verification
    # ------------------------------------
    assert isinstance(results, SensitivityResults)

    # Check types and shapes
    assert isinstance(results.sensitivities_frequencies, np.ndarray)
    assert isinstance(results.sensitivities_abs, dict)
    assert len(results.sensitivities_frequencies) == len(
        results.sensitivities_abs["Magnetic Bearing 0"]["x"]
    )

    # Check numerical values against golden values
    assert_allclose(
        results.sensitivities_frequencies[:5],
        EXPECTED_SENSITIVITY_RESULTS["frequencies_slice"],
        atol=a_tol,
        rtol=r_tol,
    )
    for amb_tag in results.max_abs_sensitivities:
        for axis in ["x", "y"]:
            assert_allclose(
                results.max_abs_sensitivities[amb_tag][axis],
                EXPECTED_SENSITIVITY_RESULTS["max_abs"][amb_tag][axis],
                atol=a_tol,
                rtol=r_tol,
            )
            assert_allclose(
                results.sensitivities_abs[amb_tag][axis][:5],
                EXPECTED_SENSITIVITY_RESULTS["abs_slice"][amb_tag][axis],
                atol=a_tol,
                rtol=r_tol,
            )
            assert_allclose(
                results.sensitivities_phase[amb_tag][axis][:5],
                EXPECTED_SENSITIVITY_RESULTS["phase_slice"][amb_tag][axis],
                atol=a_tol,
                rtol=r_tol,
            )

    assert_equal(results.sensitivity_compute_dofs, EXPECTED_SENSITIVITY_RESULTS["dofs"])

    time_results_amb_0_x = results.sensitivity_run_time_results["Magnetic Bearing 0"][
        "x"
    ]
    assert_allclose(
        results.sensitivity_run_time_results["t"][:5],
        EXPECTED_SENSITIVITY_RESULTS["time_results_slice"]["t"],
        atol=a_tol,
        rtol=r_tol,
    )
    assert_allclose(
        time_results_amb_0_x["excitation_signal"][:5],
        EXPECTED_SENSITIVITY_RESULTS["time_results_slice"]["excitation"],
        atol=a_tol,
        rtol=r_tol,
    )
    assert_allclose(
        time_results_amb_0_x["disturbed_signal"][:5],
        EXPECTED_SENSITIVITY_RESULTS["time_results_slice"]["disturbed"],
        atol=a_tol,
        rtol=r_tol,
    )
    assert_allclose(
        time_results_amb_0_x["sensor_signal"][:5],
        EXPECTED_SENSITIVITY_RESULTS["time_results_slice"]["sensor"],
        atol=a_tol,
        rtol=r_tol,
    )

    # Scenario 2: Test with `amb_tags` argument
    # -----------------------------------------
    results_tagged = rotor.run_amb_sensitivity(
        speed=1200, t_max=1e-2, dt=1e-4, amb_tags=["Magnetic Bearing 1"]
    )
    assert "Magnetic Bearing 1" in results_tagged.sensitivities
    assert "Magnetic Bearing 0" not in results_tagged.sensitivities
    assert len(results_tagged.sensitivities) == 1

    # Test for non-existent tag
    with pytest.raises(RuntimeError) as excinfo:
        rotor.run_amb_sensitivity(
            speed=1200, t_max=1e-2, dt=1e-4, amb_tags=["NonExistentAMB"]
        )
    assert "No Magnetic Bearing with the given tag was found" in str(excinfo.value)

    # Test for incorrect type for amb_tags
    with pytest.raises(ValueError) as excinfo:
        rotor.run_amb_sensitivity(
            speed=1200, t_max=1e-2, dt=1e-4, amb_tags="Magnetic Bearing 0"
        )
    assert "`amb_tags` must be a list of strings" in str(excinfo.value)

    # Scenario 3: Test with custom disturbance parameters
    # ----------------------------------------------------
    results_custom_freq = rotor.run_amb_sensitivity(
        speed=1200,
        t_max=1e-2,
        dt=1e-4,
        disturbance_min_frequency=10,
        disturbance_max_frequency=200,
    )
    # Check if max sensitivity differs, indicating parameters were used
    assert not np.allclose(
        results.max_abs_sensitivities["Magnetic Bearing 0"]["x"],
        results_custom_freq.max_abs_sensitivities["Magnetic Bearing 0"]["x"],
    )


def test_run_amb_system_identification(monkeypatch):
    rotor = rotor_example_amb_simple()
    from ross.bearings.magnetic.amb_utils import get_ambs

    expected_keys = {
        f"{amb.tag} - {axis}"
        for amb in get_ambs(rotor)
        for axis in ("v", "w")
    }

    calls = _fake_identification_workflow(monkeypatch, rotor)

    result = rotor.run_amb_system_identification(
        "time",
        n_poles=2,
        n_zeros=1,
        dt=0.1,
        speed=0,
        time_to_converge=None,
        disturbance_changing_time=0.2,
        disturbance_steady_time=0.2,
        disturbance_n_steps=2,
        disturbance_step_amplitude=10e-6,
    )

    assert isinstance(result, AmbSystemIdentificationResult)
    assert result.method == "time"
    assert {method for method, _ in calls["identify"]} == {"time"}
    assert len(calls["identify"]) == len(expected_keys)
    assert set(result.models) == expected_keys
    assert set(result.time_data) == expected_keys
    assert set(result.frequency_data) == expected_keys
    assert set(result.frequency_response) == expected_keys

    for key in expected_keys:
        model = result.models[key]
        data = result.time_data[key]
        fr_data = result.frequency_data[key]
        input_response = result.frequency_response[key]
        assert set(data) == {
            "t_ident",
            "d_ident",
            "current_ident",
            "disp_ident",
            "model_output_ident",
        }
        assert set(fr_data) == {
            "t_fr",
            "d_fr",
            "current_fr",
            "disp_fr",
            "f",
            "abs_fr",
            "phase_fr",
            "fr",
            "model_magnitude",
            "model_phase",
        }
        assert set(input_response) == {
            "outputs",
        }
        assert set(input_response["outputs"]) == expected_keys
        for output_data in input_response["outputs"].values():
            assert set(output_data) == {
                "f",
                "abs_fr",
                "phase_fr",
                "fr",
            }
            assert output_data["f"].size == output_data["fr"].size
        assert data["t_ident"].size == data["d_ident"].size
        assert data["t_ident"].size == data["model_output_ident"].size
        assert fr_data["t_fr"].size == fr_data["d_fr"].size
        assert fr_data["f"].size == fr_data["fr"].size
        for value in data.values():
            assert np.all(np.isfinite(value))
        for value in fr_data.values():
            assert np.all(np.isfinite(value))

        assert isinstance(model, ct.TransferFunction)
        assert len(model.num[0][0]) > 0
        assert len(model.den[0][0]) > 0
        assert np.all(np.isfinite(model.num[0][0]))
        assert np.all(np.isfinite(model.den[0][0]))

        assert data["t_ident"].size > 0
        assert np.all(np.diff(data["t_ident"]) >= 0)

    import ross.bearings.magnetic.amb_system_identification as amb_identification

    forced_response_calls = []
    original_forced_response = amb_identification.zoh_forced_response

    def track_forced_response(system, t, U):
        forced_response_calls.append((system, t, U))
        return original_forced_response(system, t, U)

    monkeypatch.setattr(
        amb_identification, "zoh_forced_response", track_forced_response
    )
    reduce_result = rotor.run_amb_system_identification(
        "reduce",
        num_modes=4,
        num_freqs=5,
        dt=0.01,
        time_to_converge=None,
        disturbance_changing_time=0.1,
        disturbance_steady_time=0.1,
        disturbance_n_steps=1,
    )
    assert len(forced_response_calls) == 2
    assert_allclose(forced_response_calls[0][1], forced_response_calls[1][1])
    assert_allclose(forced_response_calls[0][2], forced_response_calls[1][2])
    assert forced_response_calls[0][0] is not forced_response_calls[1][0]
    assert set(reduce_result.time_data) == expected_keys
    assert set(reduce_result.frequency_data) == expected_keys
    assert set(reduce_result.fit["time"]) == expected_keys
    assert set(reduce_result.fit["freq"]) == expected_keys
    assert set(reduce_result.fits) == expected_keys
    assert set(reduce_result.frequency_response) == expected_keys
    assert all(
        set(data["outputs"]) == expected_keys
        for data in reduce_result.frequency_response.values()
    )
    assert len(reduce_result.fits) == len(expected_keys)
    for key, data in reduce_result.time_data.items():
        assert set(data) == {
            "t_ident",
            "d_ident",
            "current_ident",
            "disp_ident",
            "model_output_ident",
        }
        assert all(np.isfinite(value).all() for value in data.values())
        assert data["t_ident"].size == data["current_ident"].size
        assert data["t_ident"].size == data["disp_ident"].size
        assert data["t_ident"].size == data["model_output_ident"].size
        expected_fit = AmbSystemIdentification._frequency_response_fitness(
            data["disp_ident"], data["model_output_ident"]
        )
        assert_allclose(reduce_result.fit["time"][key], expected_fit)
    time_figure = reduce_result.plot_time_data()
    assert len(time_figure.data) == 4 * len(expected_keys)
    assert all(
        trace.name.startswith("Current - ") for trace in time_figure.data[1::4]
    )


def test_run_amb_system_identification_rejects_unknown_method():
    rotor = rotor_example_amb_simple()

    with pytest.raises(ValueError, match="Unknown method 'unknown'"):
        rotor.run_amb_system_identification("unknown")


def test_run_amb_system_identification_reduce_has_empty_domain_data(
    monkeypatch,
):
    rotor = rotor_example_amb_simple()
    identification = AmbSystemIdentification(rotor)
    forwarded = {}

    def fake_reduction(**kwargs):
        forwarded.update(kwargs)

    monkeypatch.setattr(
        identification, "_run_amb_tf_reduction_identification", fake_reduction
    )

    result = identification.run_amb_system_identification("reduce")

    assert result.time_data == {}
    assert result.fit == {"time": {}, "freq": {}}
    assert set(forwarded["fit"]) == {"time", "freq"}
    assert "time_data" in forwarded
    assert set(forwarded["frequency_data"]) == set()
    assert set(forwarded["frequency_response"]) == set()


def test_amb_tf_identification_generates_configurable_chirp(monkeypatch):
    rotor = rotor_example_amb_simple()
    identification = AmbSystemIdentification(rotor)
    chirp_calls = []

    class FakeSystemIdentification:
        def __init__(self, i_ref, y_ref, t_ref, d_ref=None, bearing=None):
            self.freq_data = {
                "f": np.array([1.0, 2.0]),
                "open_loop_fr": np.ones(2, dtype=complex),
            }

        def identify(self, method, **kwargs):
            predicted = None if method == "freq" else np.zeros(4)
            return ct.tf([1.0], [1.0]), 0.0, predicted

    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.SystemIdentification",
        FakeSystemIdentification,
    )
    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.get_ident_disturbance",
        lambda *args, **kwargs: (np.arange(4.0), np.ones(4)),
    )
    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.compute_freq_resp",
        lambda *args: (
            np.array([1.0, 2.0]),
            np.ones(2),
            np.zeros(2),
            np.ones(2, dtype=complex),
            np.ones(2),
        ),
    )

    class FakeResponse:
        I = np.zeros((4, 4))
        v_amb = np.zeros((4, 4))

    monkeypatch.setattr(
        rotor, "run_time_response", lambda *args, **kwargs: FakeResponse()
    )

    def fake_chirp(t, **kwargs):
        chirp_calls.append((t.copy(), kwargs))
        return np.ones_like(t)

    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.chirp", fake_chirp
    )

    identification.run_amb_system_identification(
        "time",
        n_poles=2,
        n_zeros=1,
        dt=1.0,
        disturbance_chirp_duration=4.0,
        time_to_converge=None,
        disturbance_chirp_amplitude=2e-5,
        disturbance_chirp_min_frequency=0.2,
        disturbance_chirp_max_frequency=80,
    )

    assert len(chirp_calls) == 2
    t_chirp, kwargs = chirp_calls[0]
    assert_equal(t_chirp, np.arange(4.0))
    assert kwargs == {
        "f0": 0.2,
        "f1": 80,
        "t1": 3.0,
        "method": "logarithmic",
        "phi": -90,
    }


def test_amb_tf_identification_chirp_uses_default_parameters(monkeypatch):
    rotor = rotor_example_amb_simple()
    identification = AmbSystemIdentification(rotor)
    chirp_calls = []

    class FakeSystemIdentification:
        def __init__(self, i_ref, y_ref, t_ref, d_ref=None, bearing=None):
            self.freq_data = {
                "f": np.array([1.0, 2.0]),
                "open_loop_fr": np.ones(2, dtype=complex),
            }

        def identify(self, method, **kwargs):
            predicted = None if method == "freq" else np.zeros(4)
            return ct.tf([1.0], [1.0]), 0.0, predicted

    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.SystemIdentification",
        FakeSystemIdentification,
    )
    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.get_ident_disturbance",
        lambda *args, **kwargs: (np.arange(4.0), np.ones(4)),
    )
    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.compute_freq_resp",
        lambda *args: (
            np.array([1.0, 2.0]),
            np.ones(2),
            np.zeros(2),
            np.ones(2, dtype=complex),
            np.ones(2),
        ),
    )

    class FakeResponse:
        I = np.zeros((4, 4))
        v_amb = np.zeros((4, 4))

    monkeypatch.setattr(
        rotor, "run_time_response", lambda *args, **kwargs: FakeResponse()
    )
    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.chirp",
        lambda t, **kwargs: chirp_calls.append((t.copy(), kwargs)) or np.ones_like(t),
    )

    identification.run_amb_system_identification(
        "time", n_poles=2, n_zeros=1, dt=1.0, time_to_converge=None
    )

    assert len(chirp_calls) == 2
    assert chirp_calls[0][1] == {
        "f0": 1.0,
        "f1": 1000,
        "t1": 29.0,
        "method": "logarithmic",
        "phi": -90,
    }


@pytest.mark.parametrize(
    "missing", ["n_poles", "n_zeros", "disturbance_chirp_duration"]
)
def test_amb_freq_identification_validates_before_simulating(monkeypatch, missing):
    rotor = rotor_example_amb_simple()
    monkeypatch.setattr(
        rotor, "run_time_response", lambda *args, **kwargs: pytest.fail("simulated")
    )
    options = {"n_poles": 8, "n_zeros": 5, "disturbance_chirp_duration": 5.0}
    del options[missing]

    with pytest.raises(ValueError, match=missing):
        rotor.run_amb_system_identification("freq", **options)


def test_amb_freq_identification_rejects_fully_trimmed_chirp():
    rotor = rotor_example_amb_simple()

    with pytest.raises(ValueError, match="time_to_converge"):
        rotor.run_amb_system_identification(
            "freq", n_poles=8, n_zeros=5, disturbance_chirp_duration=1.0
        )


def _fake_identification_workflow(monkeypatch, rotor):
    """Replace simulations and identification, recording how they are called."""
    module = "ross.bearings.magnetic.amb_system_identification"
    calls = {
        "disturbance": [],
        "prbs": [],
        "simulation": [],
        "init": [],
        "identify": [],
    }
    chirp_signal = (np.arange(6.0), np.full(6, 2.0))
    prbs_signal = (np.arange(4.0), np.full(4, 3.0))

    class FakeSystemIdentification:
        def __init__(self, **kwargs):
            calls["init"].append(kwargs)
            self.t_ref = kwargs["t_ref"]
            self.freq_data = {
                "f": np.array([1.0, 2.0]),
                "open_loop_fr": np.ones(2, dtype=complex),
            }

        def identify(self, method, **kwargs):
            calls["identify"].append((method, kwargs))
            predicted = None if method == "freq" else np.zeros(self.t_ref.size)
            return ct.tf([1.0], [1.0]), -1.0, predicted

        def simulate_closed_loop(self, model, t, d):
            assert t[0] == 0  # Simulated before trimming
            return 5 * t

    def fake_disturbance(dt, method, **kwargs):
        calls["disturbance"].append((method, kwargs))
        return chirp_signal if method == "freq" else prbs_signal

    def fake_prbs(dt, **kwargs):
        calls["prbs"].append(kwargs)
        return prbs_signal

    def fake_run_time_response(speed, F, t, disturbance, **kwargs):
        calls["simulation"].append(disturbance)
        assert F.shape == (t.size, rotor.ndof)
        signal = np.tile(t[:, None], disturbance.shape[1])
        return type("Response", (), {"I": 7 * signal, "v_amb": 5 * signal})

    monkeypatch.setattr(f"{module}.SystemIdentification", FakeSystemIdentification)
    monkeypatch.setattr(f"{module}.get_ident_disturbance", fake_disturbance)
    monkeypatch.setattr(f"{module}.get_prbs_ident_disturbance", fake_prbs)
    monkeypatch.setattr(rotor, "run_time_response", fake_run_time_response)
    return calls


def test_amb_freq_identification_workflow(monkeypatch):
    from ross.bearings.magnetic.amb_utils import get_ambs

    rotor = rotor_example_amb_general_controllers()  # Two magnetic bearings
    ambs = get_ambs(rotor)
    assert len(ambs) == 2
    calls = _fake_identification_workflow(monkeypatch, rotor)

    result = rotor.run_amb_system_identification(
        "freq",
        n_poles=8,
        n_zeros=5,
        disturbance_chirp_duration=5.0,
        disturbance_chirp_amplitude=2e-5,
        disturbance_chirp_min_frequency=0.1,
        disturbance_chirp_max_frequency=0.4,
        max_nfev=10,
    )

    # Two simulations per axis: the chirp and then the stepped disturbance.
    assert [d.shape for d in calls["simulation"]] == [(6, 4), (4, 4)] * 4
    for axis in range(4):
        for d in calls["simulation"][2 * axis : 2 * axis + 2]:
            assert np.all(d[:, axis] != 0)
            assert np.all(np.delete(d, axis, axis=1) == 0)

    assert calls["disturbance"][0] == (
        "freq",
        {
            "duration": 5.0,
            "amplitude": 2e-5,
            "min_frequency": 0.1,
            "max_frequency": 0.4,
        },
    )
    assert calls["identify"][0] == (
        "freq",
        {
            "n_poles": 8,
            "n_zeros": 5,
            "min_frequency": 0.1,
            "max_frequency": 0.4,
            "max_nfev": 10,
        },
    )
    assert len(calls["init"]) == 4
    for axis, kwargs in enumerate(calls["init"]):
        assert kwargs["bearing"] is ambs[axis // 2]
    assert_equal(calls["init"][0]["d_ref"], np.full(5, 2.0))

    for key, time_data in result.time_data.items():
        assert_equal(time_data["t_ident"], [1.0, 2.0, 3.0])
        assert_equal(time_data["d_ident"], np.full(3, 3.0))
        assert_equal(time_data["model_output_ident"], time_data["disp_ident"])
        assert result.fit["time"][key] == 100.0
        assert_equal(result.frequency_data[key]["t_fr"], np.arange(1.0, 6.0))
        assert_equal(result.frequency_data[key]["d_fr"], np.full(5, 2.0))


@pytest.mark.parametrize(
    "method, changing_time, steady_time",
    [("freq", 0.02, 0.1), ("time", 0.02, 0.1)],
)
def test_amb_identification_prbs_defaults(
    monkeypatch, method, changing_time, steady_time
):
    rotor = rotor_example_amb_simple()
    calls = _fake_identification_workflow(monkeypatch, rotor)
    options = {"time_to_converge": None}
    if method in ("freq", "time"):
        options.update(n_poles=8, n_zeros=5)
    if method == "freq":
        options["disturbance_chirp_duration"] = 5.0

    def prbs_calls():
        if method == "freq":
            return calls["prbs"]
        return [kwargs for _, kwargs in calls["disturbance"]]

    rotor.run_amb_system_identification(method, **options)
    assert prbs_calls()[-1]["changing_time"] == changing_time
    assert prbs_calls()[-1]["steady_time"] == steady_time

    rotor.run_amb_system_identification(
        method, disturbance_changing_time=0.3, disturbance_steady_time=0.7, **options
    )
    assert prbs_calls()[-1]["changing_time"] == 0.3
    assert prbs_calls()[-1]["steady_time"] == 0.7


def test_amb_time_identification_fits_complete_record_then_trims(monkeypatch):
    rotor = rotor_example_amb_simple()
    calls = _fake_identification_workflow(monkeypatch, rotor)

    result = rotor.run_amb_system_identification(
        "time", n_poles=8, n_zeros=5, time_to_converge=0.5
    )

    assert calls["init"]
    for options in calls["init"]:
        assert options["t_ref"].size == 4  # The complete record is identified.
    for key, data in result.time_data.items():
        assert np.all(data["t_ident"] >= 0.5)
        assert data["t_ident"].size == data["model_output_ident"].size
        assert data["t_ident"].size < 4


def test_amb_time_identification_requires_order_before_simulating(monkeypatch):
    rotor = rotor_example_amb_simple()
    calls = _fake_identification_workflow(monkeypatch, rotor)

    with pytest.raises(ValueError, match="n_poles"):
        rotor.run_amb_system_identification("time", n_zeros=1)
    assert calls["simulation"] == []


def test_amb_time_identification_chirp_must_exceed_time_to_converge(monkeypatch):
    rotor = rotor_example_amb_simple()
    calls = _fake_identification_workflow(monkeypatch, rotor)

    with pytest.raises(ValueError, match="must be greater than 'time_to_converge'"):
        rotor.run_amb_system_identification(
            "time", n_poles=2, n_zeros=1, disturbance_chirp_duration=0.5
        )
    assert calls["simulation"] == []


def test_amb_time_identification_none_chirp_duration_uses_default(monkeypatch):
    rotor = rotor_example_amb_simple()
    _fake_identification_workflow(monkeypatch, rotor)

    result = rotor.run_amb_system_identification(
        "time",
        n_poles=2,
        n_zeros=1,
        dt=0.1,
        time_to_converge=None,
        disturbance_chirp_duration=None,
    )
    assert len(result.models) == 2


def test_amb_time_identification_forwards_options_to_time_tfest(monkeypatch):
    from types import SimpleNamespace

    import ross.bearings.magnetic.system_identification as system_identification
    from ross.bearings.magnetic.system_identification import SystemIdentification

    rotor = rotor_example_amb_simple()
    _fake_identification_workflow(monkeypatch, rotor)
    # The simulations are faked, but the real identification runs on their output.
    monkeypatch.setattr(
        "ross.bearings.magnetic.amb_system_identification.SystemIdentification",
        SystemIdentification,
    )
    received = []

    def recording_time_tfest(t, u, y, n_poles, n_zeros, **options):
        received.append({"n_poles": n_poles, "n_zeros": n_zeros, **options})
        return SimpleNamespace(to_tf=lambda: ct.tf([0.0], [1.0, 1.0]), fit_percent=0.0)

    monkeypatch.setattr(system_identification, "time_tfest", recording_time_tfest)

    rotor.run_amb_system_identification(
        "time",
        n_poles=2,
        n_zeros=1,
        init_method="svf",
        time_to_converge=None,
    )

    assert received
    for options in received:
        assert options["n_poles"] == 2
        assert options["n_zeros"] == 1
        assert "hold" not in options
        assert options["init_method"] == "svf"


def test_amb_sensor_disturbance_goes_through_the_whole_controller():
    """The simulated current must follow I = -C (Y + D), including feedthrough."""
    from ross.bearings.magnetic.amb_utils import get_ambs
    from ross.bearings.magnetic.system_identification import (
        get_chirp_ident_disturbance,
    )
    from ross.utils import compute_freq_resp

    rotor = rotor_example_amb_simple()
    controller = get_ambs(rotor)[0].get_analog_controller()
    assert ct.ss(controller).D[0, 0] != 0

    t, d = get_chirp_ident_disturbance(1e-4, 5.0, 1e-5, 1.0, 1000.0)
    disturbance = np.column_stack([d, np.zeros(t.size)])
    response = rotor.run_time_response(
        0,
        np.zeros((t.size, rotor.ndof)),
        t,
        disturbance=disturbance,
        weight=False,
        num_modes=10,
    )

    f, _, _, displacement_fr, _ = compute_freq_resp(t, response.v_amb[:, 0], d)
    _, _, _, current_fr, _ = compute_freq_resp(t, response.I[:, 0], d)
    band = (f > 5) & (f < 500)
    expected = -controller(2j * np.pi * f[band]) * (1 + displacement_fr[band])
    assert_allclose(current_fr[band], expected, rtol=1e-3)


def test_amb_freq_identification_matches_direct_response():
    """Check the sign convention of G = -T / (C (1 + T)) on the rotor model.

    With one bearing there is no coupling, so the open-loop response G_eff that
    the fit uses must be equal to the direct response between current and
    displacement. The fit and the stored data refer to the same G_eff.
    """
    from ross.bearings.magnetic.amb_system_identification import (
        AmbSystemIdentification,
    )
    from ross.utils import compute_freq_resp

    rotor = rotor_example_amb_simple()

    # 6 poles and 4 zeros are the order of this plant within the chirp range.
    # With 8 poles and 5 zeros, the poles in excess fall outside that range and
    # make the closed loop unstable, so the time validation would be lost.
    result = rotor.run_amb_system_identification(
        "freq",
        n_poles=6,
        n_zeros=4,
        dt=2e-5,
        disturbance_chirp_duration=6.0,
        disturbance_n_steps=20,
    )

    assert len(result.models) == 2
    for key, data in result.frequency_data.items():
        f_full, _, _, direct, _ = compute_freq_resp(
            data["t_fr"], data["disp_fr"], data["current_fr"]
        )
        in_chirp = np.isin(f_full, data["f"])
        assert_equal(f_full[in_chirp], data["f"])
        band = (data["f"] >= 5) & (data["f"] <= 500)
        s = 2j * np.pi * data["f"][band]
        assert_allclose(data["fr"][band], direct[in_chirp][band], rtol=1e-3)
        assert_allclose(result.models[key](s), data["fr"][band], rtol=0.02)

        model_fr = data["model_magnitude"] * np.exp(1j * data["model_phase"])
        expected_fit = AmbSystemIdentification._frequency_response_fitness(
            data["fr"], model_fr
        )
        assert_allclose(result.fit["freq"][key], expected_fit, rtol=1e-9)
        assert result.fit["time"][key] > 99


def test_amb_system_identification_plot_time_data():
    time = np.array([0.0, 0.1, 0.2])
    result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        fit={"time": {"test": 91.25, "other": 82.5}, "freq": {}},
        time_data={
            "test": {
                "t_ident": time,
                "d_ident": np.array([1.0, 2.0, 3.0]),
                "current_ident": np.array([4.0, 5.0, 6.0]),
                "disp_ident": np.array([7.0, 8.0, 9.0]),
                "model_output_ident": np.array([10.0, 11.0, 12.0]),
            },
            "other": {
                "t_ident": time,
                "d_ident": np.array([1.0, 2.0, 3.0]),
                "current_ident": np.array([4.0, 5.0, 6.0]),
                "disp_ident": np.array([7.0, 8.0, 9.0]),
                "model_output_ident": np.array([10.0, 11.0, 12.0]),
            },
        },
    )

    fig = result.plot_time_data()

    assert len(fig.data) == 8
    assert_allclose(fig.data[0].x, time)
    assert_allclose(fig.data[0].y, [1.0, 2.0, 3.0])
    assert_allclose(fig.data[2].y, [7.0, 8.0, 9.0])
    assert_allclose(fig.data[3].y, [10.0, 11.0, 12.0])
    assert fig.data[0].legendgrouptitle.text == "Fitness: 91.25%"
    assert fig.data[4].legendgrouptitle.text == "Fitness: 82.50%"
    assert fig.layout.yaxis.title.text == "Disturbance (m)"
    assert fig.layout.yaxis3.title.text == "Displacement (m)"


def test_amb_system_identification_plot_frequency_data():
    result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        fit={"time": {}, "freq": {"test": 76.5, "other": 63.25}},
        frequency_data={
            "test": {
                "t_fr": np.array([0.0, 1.0]),
                "d_fr": np.zeros(2),
                "current_fr": np.zeros(2),
                "disp_fr": np.zeros(2),
                "f": np.array([0.0, 1.0, 10.0]),
                "abs_fr": np.array([0.0, 2.0, 3.0]),
                "phase_fr": np.array([0.0, 0.2, 0.3]),
                "fr": np.array([0.0j, 2.0 + 0.1j, 3.0 + 0.2j]),
                "model_magnitude": np.array([0.0, 1.5, 2.5]),
                "model_phase": np.array([0.0, 0.1, 0.2]),
            },
            "other": {
                "t_fr": np.array([0.0, 1.0]),
                "d_fr": np.zeros(2),
                "current_fr": np.zeros(2),
                "disp_fr": np.zeros(2),
                "f": np.array([0.0, 1.0, 10.0]),
                "abs_fr": np.array([0.0, 2.0, 3.0]),
                "phase_fr": np.array([0.0, 0.2, 0.3]),
                "fr": np.array([0.0j, 2.0 + 0.1j, 3.0 + 0.2j]),
                "model_magnitude": np.array([0.0, 1.5, 2.5]),
                "model_phase": np.array([0.0, 0.1, 0.2]),
            },
        },
    )

    fig = result.plot_frequency_data(frequency_units="kHz")

    assert len(fig.data) == 8
    assert_allclose(fig.data[0].x, [0.001, 0.01])
    assert_allclose(fig.data[0].y, [2.0, 3.0])
    assert_allclose(fig.data[1].y, [1.5, 2.5])
    assert_allclose(fig.data[2].y, [0.2, 0.3])
    assert fig.data[0].legendgrouptitle.text == "Fitness: 76.50%"
    assert fig.data[4].legendgrouptitle.text == "Fitness: 63.25%"
    assert fig.layout.xaxis.type == "log"
    assert fig.layout.xaxis.matches == "x2"
    assert fig.layout.xaxis2.type == "log"
    assert fig.layout.yaxis.title.text == "Magnitude (m/A)"
    assert fig.layout.yaxis2.title.text == "Phase (rad)"


def test_amb_system_identification_plot_frequency_response():
    result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        frequency_response={
            "input": {
                "outputs": {
                    "output v": {
                        "f": np.array([0.0, 1.0, 10.0]),
                        "abs_fr": np.array([0.0, 2.0, 3.0]),
                        "phase_fr": np.array([0.0, 0.2, 0.3]),
                        "fr": np.array([0.0j, 2.0 + 0.1j, 3.0 + 0.2j]),
                    },
                    "output w": {
                        "f": np.array([0.0, 1.0, 10.0]),
                        "abs_fr": np.array([0.0, 4.0, 5.0]),
                        "phase_fr": np.array([0.0, 0.4, 0.5]),
                        "fr": np.array([0.0j, 4.0 + 0.1j, 5.0 + 0.2j]),
                    },
                }
            }
        },
    )

    fig = result.plot_frequency_response("input", frequency_units="kHz")

    assert len(fig.data) == 4
    assert_allclose(fig.data[0].x, [0.001, 0.01])
    assert_allclose(fig.data[0].y, [2.0, 3.0])
    assert_allclose(fig.data[1].y, [0.2, 0.3])
    assert_allclose(fig.data[2].y, [4.0, 5.0])
    assert_allclose(fig.data[3].y, [0.4, 0.5])
    assert fig.layout.xaxis.type == "log"
    assert fig.layout.xaxis.matches == "x2"
    assert fig.layout.xaxis2.type == "log"
    assert fig.layout.xaxis2.title.text == "Frequency (kHz)"
    assert fig.layout.yaxis.title.text == "Magnitude (m/A)"
    assert fig.layout.yaxis2.title.text == "Phase (rad)"


def test_amb_system_identification_plot_frequency_response_missing_data():
    result = AmbSystemIdentificationResult(models={}, fits={}, method="reduce")

    with pytest.warns(UserWarning, match="No frequency-response data"):
        assert result.plot_frequency_response("input") is None


def test_amb_system_identification_plot_frequency_response_missing_input_key():
    result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        frequency_response={"available input": {"outputs": {}}},
    )

    with pytest.raises(KeyError, match="missing input"):
        result.plot_frequency_response("missing input")


def test_amb_system_identification_plot_frequency_data_unwraps_phase():
    measured_phase = np.array([0.0, 3.0, 3.1, -3.1, -3.0, -2.9])
    model_phase = np.array([0.0, 2.9, 3.0, -3.0, -2.9, -2.8])
    result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        frequency_data={
            "test": {
                "f": np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0]),
                "abs_fr": np.ones(6),
                "phase_fr": measured_phase.copy(),
                "model_magnitude": np.ones(6),
                "model_phase": model_phase.copy(),
            }
        },
    )

    fig = result.plot_frequency_data()

    assert_allclose(fig.data[2].x, [1.0, 2.0, 3.0, 4.0])
    assert_allclose(fig.data[2].y, np.unwrap(measured_phase[2:]))
    assert_allclose(fig.data[3].y, np.unwrap(model_phase[2:]))
    assert np.all(np.abs(np.diff(fig.data[2].y)) < np.pi)
    assert np.all(np.abs(np.diff(fig.data[3].y)) < np.pi)
    assert_allclose(result.frequency_data["test"]["phase_fr"], measured_phase)
    assert_allclose(result.frequency_data["test"]["model_phase"], model_phase)


def test_amb_system_identification_plot_frequency_axis_starts_at_1_hz():
    frequency = np.array([0.01, 0.5, 1.0, 10.0, 100.0])
    result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        frequency_data={
            "test": {
                "f": frequency,
                "abs_fr": np.ones(5),
                "phase_fr": np.zeros(5),
                "model_magnitude": np.ones(5),
                "model_phase": np.zeros(5),
            }
        },
    )

    fig = result.plot_frequency_data()

    assert_allclose(fig.data[0].x, [1.0, 10.0, 100.0])
    assert_allclose(fig.layout.xaxis.range, [0.0, 2.0])
    assert_allclose(fig.layout.xaxis2.range, [0.0, 2.0])


def test_amb_system_identification_plot_omits_missing_fitness():
    time = np.array([0.0, 0.1])
    time_result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        fit={"time": {}, "freq": {}},
        time_data={
            "test": {
                "t_ident": time,
                "d_ident": np.zeros(2),
                "current_ident": np.zeros(2),
                "disp_ident": np.zeros(2),
                "model_output_ident": np.zeros(2),
            }
        },
    )
    frequency_result = AmbSystemIdentificationResult(
        models={},
        fits={},
        method="time",
        fit={"time": {}, "freq": {}},
        frequency_data={
            "test": {
                "f": np.array([1.0, 2.0]),
                "abs_fr": np.ones(2),
                "phase_fr": np.zeros(2),
                "model_magnitude": np.ones(2),
                "model_phase": np.zeros(2),
            }
        },
    )

    assert time_result.plot_time_data().data[0].legendgrouptitle.text is None
    assert (
        frequency_result.plot_frequency_data().data[0].legendgrouptitle.text is None
    )


def test_amb_system_identification_plot_methods_warn_without_data():
    result = AmbSystemIdentificationResult(models={}, fits={}, method="reduce")

    assert result.frequency_response == {}

    with pytest.warns(UserWarning, match="No time-domain data"):
        assert result.plot_time_data() is None
    with pytest.warns(UserWarning, match="No frequency-domain data"):
        assert result.plot_frequency_data() is None


def test_amb_time_response_is_finite_for_complex_controllers():
    from ross.bearings.magnetic.amb_models import (
        rotor_example_amb_complex_controllers,
    )
    from ross.bearings.magnetic.amb_time_response import AmbTimeResponse

    t = np.linspace(0, 0.5, 5001)
    sim = AmbTimeResponse(
        rotor_example_amb_complex_controllers(), t=t, speed=0, x_0=1e-4
    )
    _, x, _ = sim.run()

    assert np.all(np.isfinite(x))


def test_amb_time_response_balancing_keeps_simple_rotor_response(monkeypatch):
    import ross.bearings.magnetic.amb_time_response as amb_time_response
    from ross.bearings.magnetic.amb_time_response import AmbTimeResponse

    t = np.linspace(0, 0.5, 5001)
    _, balanced, _ = AmbTimeResponse(
        rotor_example_amb_simple(), t=t, speed=0, x_0=1e-4
    ).run()

    def identity_balance(A, permute, separate):
        return A, (np.ones(A.shape[0]), None)

    monkeypatch.setattr(amb_time_response, "matrix_balance", identity_balance)
    _, unbalanced, _ = AmbTimeResponse(
        rotor_example_amb_simple(), t=t, speed=0, x_0=1e-4
    ).run()

    assert_allclose(
        balanced, unbalanced, rtol=1e-6, atol=1e-6 * np.max(np.abs(unbalanced))
    )


def test_amb_time_identification_matches_frf_in_sign_and_gain(monkeypatch):
    import ross.bearings.magnetic.system_identification as system_identification
    from ross.bearings.magnetic.amb_utils import get_ambs

    monkeypatch.setattr(system_identification, "rng", np.random.default_rng(0))
    rotor = rotor_example_amb_simple()
    result = rotor.run_amb_system_identification(
        "time", n_poles=2, n_zeros=1, dt=1e-4
    )

    assert set(result.models) == {
        f"{amb.tag} - {axis}" for amb in get_ambs(rotor) for axis in ("v", "w")
    }
    for key in result.models:
        data = result.frequency_data[key]
        in_band = (data["f"] >= 1.0) & (data["f"] <= 1000.0)
        model_fr = data["model_magnitude"] * np.exp(1j * data["model_phase"])
        measured = data["fr"][in_band]
        error = np.linalg.norm(measured - model_fr[in_band]) / np.linalg.norm(measured)
        assert error < 0.10, key


def test_amb_time_identification_complex_rotor_meets_frequency_criterion(monkeypatch):
    import ross.bearings.magnetic.system_identification as system_identification
    from ross.bearings.magnetic.amb_models import rotor_example_amb_complex_controllers

    monkeypatch.setattr(system_identification, "rng", np.random.default_rng(1))
    result = rotor_example_amb_complex_controllers().run_amb_system_identification(
        "time", n_poles=6, n_zeros=4, dt=1e-4
    )

    for key in result.models:
        assert result.fit["time"][key] > 99, key
        assert result.fit["freq"][key] > 95, key


def _user_chirp(dt, duration, min_frequency, max_frequency):
    """Return the chirp that ``method="freq"`` generates by default, as ``(t, u)``."""
    from ross.bearings.magnetic.system_identification import get_ident_disturbance

    return get_ident_disturbance(
        dt,
        "freq",
        duration=duration,
        amplitude=10e-6,
        min_frequency=min_frequency,
        max_frequency=max_frequency,
    )


def test_user_chirp_reproduces_generated_freq_identification():
    """A user chirp equal to the generated one gives the same models and data."""
    rotor = rotor_example_amb_simple()
    generated = rotor.run_amb_system_identification(
        "freq",
        n_poles=2,
        n_zeros=1,
        dt=1e-3,
        disturbance_chirp_duration=5.0,
        disturbance_chirp_min_frequency=1.0,
        disturbance_chirp_max_frequency=100.0,
        max_nfev=50,
    )
    user = rotor.run_amb_system_identification(
        "freq",
        n_poles=2,
        n_zeros=1,
        dt=1e-3,
        disturbance_signal=_user_chirp(1e-3, 5.0, 1.0, 100.0),
        disturbance_chirp_min_frequency=1.0,
        disturbance_chirp_max_frequency=100.0,
        max_nfev=50,
    )

    for key in generated.models:
        assert_allclose(user.models[key].den, generated.models[key].den, rtol=1e-12)
        assert_allclose(user.models[key].num, generated.models[key].num, rtol=1e-12)
        assert user.fit["freq"][key] == pytest.approx(
            generated.fit["freq"][key], rel=1e-12
        )
        assert_equal(
            user.frequency_data[key]["d_fr"], generated.frequency_data[key]["d_fr"]
        )


def test_user_time_identification_is_deterministic():
    rotor = rotor_example_amb_simple()
    signal = _user_chirp(1e-4, 3.0, 1.0, 300.0)
    options = dict(
        n_poles=2,
        n_zeros=1,
        dt=1e-4,
        disturbance_chirp_duration=3.0,
        disturbance_signal=signal,
    )

    first = rotor.run_amb_system_identification("time", **options)
    second = rotor.run_amb_system_identification("time", **options)

    for key in first.models:
        assert_equal(first.models[key].den, second.models[key].den)
        assert_equal(first.models[key].num, second.models[key].num)
        assert first.fit["time"][key] == second.fit["time"][key]


def test_user_disturbance_is_stored_on_the_identification_samples():
    rotor = rotor_example_amb_simple()
    t, u = _user_chirp(1e-3, 3.0, 1.0, 100.0)
    result = rotor.run_amb_system_identification(
        "time",
        n_poles=2,
        n_zeros=1,
        dt=1e-3,
        disturbance_signal=(t, u),
        disturbance_chirp_duration=3.0,
        time_to_converge=None,
    )

    for data in result.time_data.values():
        assert_equal(data["t_ident"], t)
        assert_equal(data["d_ident"], u)


def test_estimated_band_is_reported_for_each_direction():
    rotor = rotor_example_amb_simple()
    t, u = _user_chirp(1e-3, 3.0, 1.0, 100.0)
    with pytest.warns(UserWarning, match="Frequency band used"):
        result = rotor.run_amb_system_identification(
            "freq",
            n_poles=2,
            n_zeros=1,
            dt=1e-3,
            disturbance_signal=(t, u),
            time_to_converge=1.0,
            max_nfev=10,
        )

    # Calibration (plan D14): the Hann-window estimate of a 1-100 Hz chirp ends near
    # 77 Hz, because the chirp ends at the edge of the window, where it is attenuated.
    for data in result.frequency_data.values():
        low, high = data["fit_band"]
        assert low <= 1.5
        assert high >= 0.7 * 100.0


@pytest.mark.parametrize(
    ("method", "kwargs", "error", "message"),
    [
        (
            "freq",
            {"disturbance_chirp_min_frequency": 1.0},
            ValueError,
            "must be given together",
        ),
        (
            "time",
            {"disturbance_step_amplitude": 1e-5},
            ValueError,
            "disturbance_step_amplitude",
        ),
        (
            "time",
            {"disturbance_band_threshold_db": -20.0},
            ValueError,
            "requires 'disturbance_signal'",
        ),
        ("time", {"hold": "foh"}, TypeError, "'hold' was removed"),
        ("time", {"dt": 2e-4}, ValueError, "does not match"),
        ("time", {"time_to_converge": 5.0}, ValueError, "no samples at or after"),
        (
            "time",
            {"disturbance_chirp_duration": 0.5},
            ValueError,
            "must be greater than 'time_to_converge'",
        ),
    ],
)
def test_user_disturbance_argument_errors(method, kwargs, error, message):
    rotor = rotor_example_amb_simple()
    t = np.arange(2001) * 1e-4
    u = np.sin(2 * np.pi * 50.0 * t)
    u[0] = 0.0
    options = {"n_poles": 2, "n_zeros": 1, **kwargs}
    if "hold" not in kwargs and "disturbance_band_threshold_db" not in kwargs:
        options["disturbance_signal"] = (t, u)

    with pytest.raises(error, match=message):
        rotor.run_amb_system_identification(method, **options)


def test_user_disturbance_dict_must_cover_every_direction():
    rotor = rotor_example_amb_simple()
    t, u = _user_chirp(1e-3, 3.0, 1.0, 100.0)

    with pytest.raises(ValueError, match="missing the directions"):
        rotor.run_amb_system_identification(
            "reduce", disturbance_signal={"AMB_1 - w": (t, u)}, dt=1e-3
        )


def test_time_method_warns_for_a_coarse_user_step():
    from ross.bearings.magnetic.amb_system_identification import (
        AmbSystemIdentification,
    )

    rotor = rotor_example_amb_simple()
    t = np.arange(4001) * 2e-4
    u = np.sin(2 * np.pi * 20.0 * t)
    u[0] = 0.0

    with pytest.warns(UserWarning, match="larger than 0.0001 s"):
        AmbSystemIdentification(rotor)._resolve_user_disturbances(
            "time", disturbance_signal=(t, u), time_to_converge=None
        )


def test_user_reduce_disturbance_reaches_every_channel_and_dict_is_per_channel():
    rotor = rotor_example_amb_simple()
    t = np.arange(801) * 0.01
    u1 = 1e-5 * np.sin(2 * np.pi * 0.7 * t)
    u1[0] = 0.0
    u2 = 1e-5 * np.cos(2 * np.pi * 0.9 * t)
    u2[0] = 1e-5
    # One bearing gives two directions; index 0 is "w" and index 1 is "v".
    keys = ["AMB_1 - w", "AMB_1 - v"]

    single = rotor.run_amb_system_identification(
        "reduce",
        dt=0.01,
        num_modes=4,
        time_to_converge=None,
        disturbance_signal=(t, u1),
    )
    for key in keys:
        assert_equal(single.time_data[key]["d_ident"], u1)
        assert_equal(single.time_data[key]["t_ident"], t)

    per_channel = {key: (t, u1 if index % 2 == 0 else u2) for index, key in enumerate(keys)}
    result = rotor.run_amb_system_identification(
        "reduce",
        dt=0.01,
        num_modes=4,
        time_to_converge=None,
        disturbance_signal=per_channel,
    )
    # Each channel keeps its own disturbance, in the order of the direction keys.
    for index, key in enumerate(keys):
        assert_equal(result.time_data[key]["d_ident"], u1 if index % 2 == 0 else u2)


def test_user_time_identification_stores_the_samples_after_the_cut():
    rotor = rotor_example_amb_simple()
    t, u = _user_chirp(1e-3, 3.0, 1.0, 100.0)
    result = rotor.run_amb_system_identification(
        "time",
        n_poles=2,
        n_zeros=1,
        dt=1e-3,
        disturbance_signal=(t, u),
        disturbance_chirp_duration=3.0,
        time_to_converge=1.0,
    )

    keep = t >= 1.0
    for data in result.time_data.values():
        assert_equal(data["d_ident"], u[keep])
        assert_equal(data["t_ident"], t[keep])


def test_user_chirp_band_estimate_matches_explicit_band_fit():
    rotor = rotor_example_amb_simple()
    t, u = _user_chirp(1e-3, 5.0, 1.0, 100.0)
    common = dict(
        n_poles=2,
        n_zeros=1,
        dt=1e-3,
        disturbance_signal=(t, u),
        time_to_converge=1.0,
        max_nfev=50,
    )
    with pytest.warns(UserWarning, match="Frequency band used"):
        estimated = rotor.run_amb_system_identification("freq", **common)
    explicit = rotor.run_amb_system_identification(
        "freq",
        disturbance_chirp_min_frequency=1.0,
        disturbance_chirp_max_frequency=100.0,
        **common,
    )

    # The two models must agree in the band where the excitation has energy.
    f = 2 * np.pi * np.logspace(np.log10(2.5), np.log10(76.0), 100)
    for key in estimated.models:
        reference = np.abs(explicit.models[key](1j * f))
        difference = np.abs(estimated.models[key](1j * f) - explicit.models[key](1j * f))
        assert np.max(difference / reference) < 0.02, key


def test_user_band_above_nyquist_warns_before_identifying(monkeypatch):
    from ross.bearings.magnetic.amb_system_identification import (
        AmbSystemIdentification,
    )

    def stop(self, method, **options):
        raise RuntimeError("stop after the warning")

    monkeypatch.setattr(SystemIdentification, "identify", stop)
    rotor = rotor_example_amb_simple()
    t, u = _user_chirp(1e-3, 3.0, 1.0, 100.0)

    with pytest.warns(UserWarning, match="above the Nyquist frequency"):
        with pytest.raises(RuntimeError, match="stop after the warning"):
            AmbSystemIdentification(rotor).run_amb_system_identification(
                "freq",
                n_poles=2,
                n_zeros=1,
                dt=1e-3,
                disturbance_signal=(t, u),
                disturbance_chirp_min_frequency=1.0,
                disturbance_chirp_max_frequency=600.0,
                time_to_converge=1.0,
            )
