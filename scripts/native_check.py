#!/usr/bin/env python3
"""
native_check.py -- run every native guardrail preset from a fresh configure.

Reads config/native_guardrails.yaml, refuses to run in a cloud-synced tree, and
for each preset: deletes its build directory, configures, builds and runs its
tests. Tests run side by side, as many as the machine's cores and memory allow;
timing tests run alone after them, and fuzzers one at a time, so each gets the
same machine every time. Exit 0 only if every preset passed.

  python scripts/native_check.py               # every preset in the policy
  python scripts/native_check.py dev tsan      # just these
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from workspace_guard import warn_if_synced  # noqa: E402

NATIVE = ROOT / "native"
POLICY = ROOT / "config" / "native_guardrails.yaml"


def positive(value: object, kinds: tuple[type, ...]) -> bool:
    return isinstance(value, kinds) and not isinstance(value, bool) and value > 0


def load_policy(path: Path = POLICY) -> dict:
    policy = yaml.safe_load(path.read_text())
    if not isinstance(policy, dict) or not policy.get("presets"):
        raise ValueError(f"{path}: needs a non-empty 'presets' list")
    for key in ("fuzz_seconds", "test_worker_memory_mb"):
        if not positive(policy.get(key), (int,)):
            raise ValueError(f"{path}: {key} must be a positive whole number")
    share = policy.get("test_memory_share")
    if not positive(share, (int, float)) or share > 1:
        raise ValueError(f"{path}: test_memory_share must be over 0 and at most 1")
    timed = policy.get("timed_presets")
    if not isinstance(timed, list) or not set(timed) <= set(policy["presets"]):
        raise ValueError(f"{path}: timed_presets must be a list of names from 'presets'")
    return policy


def memory_mb() -> float:
    """This machine's physical memory."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20


def workers(policy: dict, cores: int, memory: float) -> int:
    """How many tests to run at once: one per core, fewer if they would not fit in the memory share."""
    fit = int(memory * policy["test_memory_share"] // policy["test_worker_memory_mb"])
    return max(1, min(cores, fit))


def test_commands(preset: str, policy: dict, at_once: int) -> list[list[str]]:
    ctest = ["ctest", "--preset", preset]
    if preset == "fuzz":
        return [ctest]  # one at a time: a fuzzer finds as much as the core it is given
    if preset not in policy["timed_presets"]:
        return [[*ctest, "-j", str(at_once)]]
    return [[*ctest, "-j", str(at_once), "-LE", "timing"], [*ctest, "-L", "timing"]]


def commands(preset: str, policy: dict, at_once: int) -> list[list[str]]:
    configure = ["cmake", "--preset", preset]
    if preset == "fuzz":
        configure.append(f"-DEXOSUIT_FUZZ_SECONDS={policy['fuzz_seconds']}")
    return [configure, ["cmake", "--build", "--preset", preset], *test_commands(preset, policy, at_once)]


def run_preset(preset: str, policy: dict, at_once: int) -> bool:
    shutil.rmtree(NATIVE / "build" / preset, ignore_errors=True)
    started = time.monotonic()
    for command in commands(preset, policy, at_once):
        result = subprocess.run(command, cwd=NATIVE, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[{preset}] FAILED: {' '.join(command)}\n{result.stdout[-4000:]}{result.stderr[-4000:]}")
            return False
    print(f"[{preset}] passed in {time.monotonic() - started:.0f} s")
    return True


def main(argv: list[str]) -> int:
    if warn_if_synced(ROOT):
        return 2
    policy = load_policy()
    presets = argv or policy["presets"]
    unknown = [p for p in presets if p not in policy["presets"]]
    if unknown:
        print(f"not in {POLICY.name}: {unknown}")
        return 2
    at_once = workers(policy, os.cpu_count() or 1, memory_mb())
    print(f"tests at once: {at_once}")
    results = {preset: run_preset(preset, policy, at_once) for preset in presets}
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
