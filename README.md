# Trinity Exosuit

Real-time flight control for a **simulated** four-thruster exosuit: a C++20 safety limiter and thrust
allocator, flown closed-loop against a MuJoCo rigid-body model.

> **Simulation only.** No suit hardware exists. Nothing here has flown, been tested on a flight computer, or is
> fit to control real equipment or carry a person. Masses, thrust, lag and power are design assumptions.

<p align="center">
  <img src="docs/images/suit_front.png" width="46%" alt="Render of the simulated exosuit, front three-quarter view">
  <img src="docs/images/suit_back.png" width="46%" alt="Render of the simulated exosuit, back three-quarter view">
</p>

## How it works

```
pilot or AI brain ──goals──▶ controller (Python) ──thrust request──▶ safety limiter (C++20)
        ▲                                                                   │ screen, watchdog, braking barriers,
        │                                                                   │ attitude, QP allocation, exact check
        └──────── telemetry ◀── MuJoCo: articulated body, ◀── 4 setpoints ──┘
                                thruster lag, gimbals, wind
```

- **Every thrust command passes the limiter.** It enforces the ceiling, floor, descent-rate, slew and tilt limits,
  and flies a controlled descent if the brain goes silent or a health limit trips.
- **Thrust allocation is a prioritized QP** (Goldfarb-Idnani, written for this project) over the gimbal cones of two boot
  and two palm thrusters. It keeps enough torque in reserve to stay upright.
- **Every solution is checked exactly before use.** If a solve or check fails, the limiter holds the last verified
  answer and descends.
- **The model is checked too.** The MuJoCo plant is compared with an independent C++ reference plant, and the
  simulation refuses to arm if its physics drifts from the spec.

## Results

Measured in simulation on 2026-12-26, on an Apple M1 development Mac.

| Check | Result |
|---|---|
| 408 landings with lagged thrusters, from states that allow a soft landing | all pass; fastest touchdown 0.486 m/s (limit 0.5) |
| 24 landings that start too low and too slow-slewing for any soft landing | 1.21 to 1.54 m/s, within 0.09 m/s of the computed best possible |
| 432 landings, idealized point-mass thrust | all pass |
| Limiter tick, arm swing with thruster faults, fault ticks only | p99.9 of 192 to 222 µs over five runs (budget 300 µs) |
| Allocator fuzzing | 50,909 runs in five minutes, no failure |
| Native suites | release, AddressSanitizer + UBSan, ThreadSanitizer and fuzz presets pass |

Timing is thread CPU time on a desktop-class processor, with nothing else running. It says nothing yet about an
embedded flight computer. Method and full numbers: [`step4_lag_aware_landing.md`](docs/specs/step4_lag_aware_landing.md) §7 and §8.

## Run it

Needs Python 3.12, CMake and a C++20 compiler.

```bash
git clone https://github.com/drussell23/trinity-exosuit-sim.git && cd trinity-exosuit-sim
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
(cd native && cmake --preset release && cmake --build --preset release)

python scripts/view_suit_3d.py            # take off, hover and land in MuJoCo's viewer
python scripts/landing_sweep_3d.py --live # the landing sweep above
```

The viewer draws simple physics shapes unless the armour has been built with Blender
(`python scripts/build_suit_model.py`). The drawn suit has no mass or collisions, so the flight is the same either way.

**Browser flight display:** `python scripts/serve_suit.py` in one terminal, then
`cd frontend/web && npm install && npm run serve` in another. It opens at http://localhost:8080.

**Tests:**

```bash
(cd native && ctest --preset release)
for d in backend/aerodynamics backend/safety backend/sim3d backend/stream backend/electrical assets/exosuit scripts; do
  (cd "$d" && python -m pytest -q)
done
node --test frontend/web/tests/*.test.js
```

## Where to look

| Path | What it is |
|---|---|
| [`native/`](native/README.md) | C++20 limiter, attitude loop, QP allocator; unit, closed-loop, timing and fuzz tests |
| `backend/sim3d/` | MuJoCo model built from the spec, thruster and wind models, reference-plant parity |
| `backend/safety/` | Python bindings, and an independent SciPy check of the allocator |
| `backend/stream/`, [`protocol/`](protocol/README.md) | Telemetry and intents over TCP and WebSocket, from one protobuf schema |
| `config/` | Every physical value and safety limit, in one place each |
| [`docs/specs/`](docs/specs/multi_thruster_flight.md) | Design specs, including what failed and why it changed |
| `assets/exosuit/` | The suit's look, generated in Python and Blender |

## Known limits

- The simulation is only as good as its assumptions; there is no hardware data to calibrate it.
- Heavy load beside it pushed fault-tick timing over budget, and it has not been tried on an embedded processor.
- A thruster that fails while still reporting itself healthy is not detected yet
  ([spec](docs/specs/step5_thruster_faults.md)).
- Power and energy storage are not solved. The proposed battery would hold a hover for only seconds.

## Licence

Apache 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The three sheets in `docs/reference/` are
AI-generated design references.
