"""The envelope fails closed; Python, C and the .proto agree on every struct."""
import ctypes
import re
import shutil
import subprocess
import sys

import pytest
import yaml

from backend.safety import abi
from backend.safety.envelope import EnvelopeError, load_envelope, validate_envelope
from backend.flight_control import FlightControlError, load_flight_control
from backend.safety.allocator import point_mass_thrusters
from backend.safety.limiter import Geometry, NativeLibraryError, SafetyLimiter, load_library
from backend.suit_spec import load_suit_spec

VEHICLE = {"mass_kg": 100.0, "gravity_m_s2": 9.80665}
CONTROL_DT_S = 0.01


def arm(envelope, vehicle=VEHICLE, **options):
    """A point-mass limiter with N-120's thrusters, as sim3d arms one."""
    return SafetyLimiter(envelope, vehicle, point_mass_thrusters(load_suit_spec()), CONTROL_DT_S, **options)


def write(tmp_path, values):
    path = tmp_path / "envelope.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


def test_the_shipped_envelope_arms():
    with arm(load_envelope()):
        pass


@pytest.mark.parametrize("change, message", [
    (lambda e: e.pop("watchdog_timeout_ms"), "missing"),
    (lambda e: e.update(extra_bound=1.0), "unknown"),
    (lambda e: e.update(max_tilt_rad=float("nan")), "finite"),
    (lambda e: e.update(max_altitude_m=float("inf")), "finite"),
    (lambda e: e.update(min_battery_soc=True), "number"),
    (lambda e: e.update(max_temp_c="hot"), "number"),
])
def test_malformed_envelope_never_reaches_the_limiter(tmp_path, change, message):
    values = load_envelope()
    change(values)
    with pytest.raises(EnvelopeError, match=message):
        load_envelope(write(tmp_path, values))


def test_a_section_holds_the_fields_named_after_it(tmp_path):
    flat = load_envelope()
    split = {k: v for k, v in flat.items() if not k.startswith("balance_")}
    split["balance"] = {k.removeprefix("balance_"): v for k, v in flat.items() if k.startswith("balance_")}
    assert load_envelope(write(tmp_path, split)) == flat
    with pytest.raises(EnvelopeError, match="given twice"):
        load_envelope(write(tmp_path, {**split, "balance_capture_gain": 1.0}))


@pytest.mark.parametrize("field, value", [
    ("max_altitude_m", -5.0),            # ceiling below the floor
    ("max_thrust_n", 500.0),             # cannot lift 100 kg
    ("min_battery_soc", 1.5),
    ("brake_authority_fraction", 0.0),
    ("failsafe_descent_rate_m_s", 50.0),  # faster than the allowed descent
])
def test_unsafe_envelope_is_refused_by_the_native_rules_and_named(field, value):
    values = {**load_envelope(), field: value}
    with pytest.raises(EnvelopeError, match=f"SafetyEnvelope.{field}"):
        arm(values)


def test_unsafe_vehicle_is_refused_and_named():
    with pytest.raises(EnvelopeError, match="VehicleParams.mass_kg"):
        arm(load_envelope(), {"mass_kg": -1.0, "gravity_m_s2": 9.8})


def test_an_envelope_the_thrusters_cannot_make_is_refused():
    """2300 N promised, the four thrusters make 2200 N together (step 3 check_geometry)."""
    with pytest.raises(EnvelopeError, match="SafetyEnvelope.max_thrust_n"):
        arm({**load_envelope(), "max_thrust_n": 2300.0})


def test_flight_control_and_geometry_refusals_are_named():
    with pytest.raises(FlightControlError, match="attitude_natural_frequency_rad_s"):
        arm(load_envelope(), flight_control={**load_flight_control(), "attitude_natural_frequency_rad_s": 40.0})
    with pytest.raises(FlightControlError, match="geometry"):
        arm(load_envelope(), geometry=Geometry.THRUSTER_GEOMETRY_UNSPECIFIED)


def test_unreadable_or_non_mapping_envelope_fails_closed(tmp_path):
    with pytest.raises(EnvelopeError, match="cannot read"):
        load_envelope(tmp_path / "absent.yaml")
    with pytest.raises(EnvelopeError, match="mapping"):
        validate_envelope([1, 2, 3])


def test_every_struct_matches_the_library_layout():
    lib = load_library()  # raises NativeLibraryError on any size mismatch
    for message in abi.STRUCTS:
        size = ctypes.c_size_t()
        assert lib.exosuit_abi_struct_size(abi.c_name(message).encode(), ctypes.byref(size)) == 0
        assert size.value == ctypes.sizeof(abi.STRUCTS[message])


def test_the_braking_horizon_reaches_python_field_for_field():
    """Climbing, the stop sits below the ceiling by the margin: the binding keeps each value in its own field."""
    import numpy as np
    from backend.safety.limiter import Barrier, Telemetry, ThrusterEcho, suit_state
    envelope = load_envelope()
    limiter = arm(envelope)
    echo = ThrusterEcho(limiter.thrusters)
    status = None
    for tick in range(1, 31):
        climbing = suit_state(np.array([0.0, 50.0, 0.0, 0.0, 6.0, 0.0]), False, Telemetry(0.9, 40.0), 0.0,
                              echo.telemetry())
        status = limiter.evaluate(climbing, (tick, [0.0, 981.0, 0.0]), tick * 10_000_000)
        echo.observe(status)
    assert status.braking_toward == Barrier.BARRIER_CEILING
    # 6 m/s brakes within metres of the suit, far below a ceiling hundreds of metres up: each value in its field
    assert 50.0 < status.stopping_altitude_m < 50.0 + 6.0 ** 2 / 2.0 < envelope["max_altitude_m"] / 2.0
    assert status.stopping_altitude_m == pytest.approx(envelope["max_altitude_m"] - status.braking_margin_m)


def test_a_library_of_another_abi_major_is_refused_at_bind_time(monkeypatch):
    """A binding written for another ABI never talks to this library: refused before any call."""
    import backend.safety.limiter as limiter
    monkeypatch.setattr(limiter, "ABI_MAJOR", limiter.ABI_MAJOR + 1)
    with pytest.raises(NativeLibraryError, match=f"binding needs {limiter.ABI_MAJOR}.x"):
        load_library()


def test_a_struct_laid_out_differently_is_refused_at_bind_time(monkeypatch):
    """A SafetyStatus missing the braking horizon (the ABI 1 layout) would be overrun by the library."""
    import backend.safety.limiter as limiter
    status = abi.STRUCTS["SafetyStatus"]
    older = type(status.__name__, (ctypes.Structure,), {"_fields_": status._fields_[:5]})
    monkeypatch.setattr(limiter, "STRUCTS", {**abi.STRUCTS, "SafetyStatus": older})
    with pytest.raises(NativeLibraryError, match="exosuit_safety_status is .* bytes in the library"):
        load_library()


def test_missing_library_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("EXOSUIT_NATIVE_LIB", str(tmp_path / "nope.dylib"))
    with pytest.raises(OSError):
        load_library()
    monkeypatch.delenv("EXOSUIT_NATIVE_LIB")
    monkeypatch.setattr("backend.safety.limiter.BUILD_ROOT", tmp_path)
    with pytest.raises(NativeLibraryError, match="cmake --preset"):
        load_library()


@pytest.mark.skipif(shutil.which("protoc") is None, reason="protoc not installed: cannot regenerate to compare")
def test_generated_header_and_manifest_are_current():
    result = subprocess.run([sys.executable, str(abi.REPO_ROOT / "protocol" / "codegen.py"), "--check"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_function_size_limit_is_one_number():
    policy = yaml.safe_load((abi.REPO_ROOT / "config" / "native_guardrails.yaml").read_text())
    tidy = (abi.REPO_ROOT / "native" / ".clang-tidy").read_text()
    threshold = re.search(r"readability-function-size\.LineThreshold:\s*(\d+)", tidy)
    assert threshold and int(threshold.group(1)) == policy["max_function_lines"]


@pytest.mark.parametrize("value", [1, 0, 1.0, "true", None])
def test_a_switch_is_only_true_or_false(value):
    with pytest.raises(EnvelopeError, match="floor_barrier_single_fault_tolerant must be true or false"):
        validate_envelope({**load_envelope(), "floor_barrier_single_fault_tolerant": value})
