"""native_check: as many tests at once as fit, timing tests alone, fuzzers one at a time, and a bad policy refused."""
import json

import pytest
import yaml

import native_check as check

POLICY = check.load_policy()


@pytest.mark.parametrize("cores, memory_mb, expected", [
    (8, 16384, 8),     # room for more than there are cores
    (32, 8192, 8),     # half of 8 GB holds eight workers of 512 MB
    (8, 512, 1),       # never none
    (1, 65536, 1),
])
def test_workers_follow_the_cores_and_the_memory(cores, memory_mb, expected):
    policy = {"test_worker_memory_mb": 512, "test_memory_share": 0.5}
    assert check.workers(policy, cores, memory_mb) == expected


def test_a_timing_test_never_runs_beside_another():
    beside, alone = check.test_commands("release", POLICY, 8)
    assert beside[-4:] == ["-j", "8", "-LE", "timing"]
    assert alone == ["ctest", "--preset", "release", "-L", "timing"]


def test_every_other_preset_runs_all_its_tests_in_one_go():
    for preset in set(POLICY["presets"]) - set(POLICY["timed_presets"]) - {"fuzz"}:
        assert check.test_commands(preset, POLICY, 8) == [["ctest", "--preset", preset, "-j", "8"]]
    assert check.test_commands("fuzz", POLICY, 8) == [["ctest", "--preset", "fuzz"]]


def test_an_empty_timing_run_is_an_error():
    """The presets refuse a run that selects no test, so a lost `timing` label fails release and cannot skip the budget."""
    presets = json.loads((check.NATIVE / "CMakePresets.json").read_text())["testPresets"]
    assert next(p for p in presets if p["name"] == "base")["execution"]["noTestsAction"] == "error"
    assert all(p["inherits"] == "base" for p in presets if p["name"] != "base")


@pytest.mark.parametrize("change", [
    {"test_worker_memory_mb": 0}, {"test_worker_memory_mb": True}, {"test_memory_share": 1.5}, {"test_memory_share": None},
    {"timed_presets": ["relase"]}, {"timed_presets": None}, {"fuzz_seconds": 0}, {"presets": []},
])
def test_a_bad_policy_is_refused(tmp_path, change):
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump({**POLICY, **change}))
    with pytest.raises(ValueError):
        check.load_policy(path)
