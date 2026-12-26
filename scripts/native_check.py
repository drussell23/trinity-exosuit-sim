#!/usr/bin/env python3
"""
native_check.py -- run every native guardrail preset from a fresh configure.

Reads config/native_guardrails.yaml (presets, fuzz_seconds), refuses to run in a
cloud-synced tree, and for each preset: deletes its build directory, configures,
builds and runs its tests. Exit 0 only if every preset passed.

  python scripts/native_check.py               # every preset in the policy
  python scripts/native_check.py dev tsan      # just these
"""
from __future__ import annotations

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


def load_policy() -> dict:
    policy = yaml.safe_load(POLICY.read_text())
    if not isinstance(policy, dict) or not policy.get("presets"):
        raise ValueError(f"{POLICY}: needs a non-empty 'presets' list")
    seconds = policy.get("fuzz_seconds")
    if not isinstance(seconds, int) or isinstance(seconds, bool) or seconds <= 0:
        raise ValueError(f"{POLICY}: fuzz_seconds must be a positive whole number")
    return policy


def commands(preset: str, policy: dict) -> list[list[str]]:
    configure = ["cmake", "--preset", preset]
    if preset == "fuzz":
        configure.append(f"-DEXOSUIT_FUZZ_SECONDS={policy['fuzz_seconds']}")
    return [configure, ["cmake", "--build", "--preset", preset], ["ctest", "--preset", preset]]


def run_preset(preset: str, policy: dict) -> bool:
    shutil.rmtree(NATIVE / "build" / preset, ignore_errors=True)
    started = time.monotonic()
    for command in commands(preset, policy):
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
    results = {preset: run_preset(preset, policy) for preset in presets}
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
