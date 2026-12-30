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
- **A failed thruster is noticed and shut off.** Each one's thrust reading is checked against what it should be making, and until
  one fails the floor barrier brakes early enough to lose any of the four.
- **A landed suit balances itself.** With its thrusters idle, powered ankles push against the floor to keep it upright. In the air
  they are locked.
- **The model is checked too.** The MuJoCo plant is compared with an independent C++ reference plant, and the
  simulation refuses to arm if its physics drifts from the spec.

## Results

Measured in simulation on 2026-12-26 to 30, on an Apple M1 development Mac.

| Check | Result |
|---|---|
| 408 landings with lagged thrusters, from states that allow a soft landing | all pass; fastest touchdown 0.493 m/s (limit 0.5) |
| 24 landings that start too low and too slow-slewing for any soft landing | fastest 1.533 m/s, where the best any thrust could do is 1.532 |
| 432 landings, idealized point-mass thrust | all pass |
| 288 landings in which a boot thruster dies 0.3 to 4 m up | all under the 1.5 m/s bound; worst touchdown 1.37 m/s |
| 80 touchdowns that end in a fall, before the ankles were added | the suit switched itself off every time and none rose over 2 cm; before this rule, up to 28.5 m |
| 200 random flights that lose a thruster, pilot weighed exactly | all land at 0.497 m/s or less and stay standing |
| The same 200, pilot weighed wrong (3 % mass, 0.5 cm balance) | nobody falls; 4 land just over the 0.5 m/s limit, at up to 0.512 |
| The same 200, weighed wrong, with sensor noise and 20 ms of delay | **3 fail**: 1 falls, and touchdowns reach 0.97 m/s |
| Limiter tick where a thruster dies | under 240 µs in 20 runs, each tick the fastest of three tries (budget 300 µs) |
| Limiter tick, 99.9th percentile over every tick | under 218 µs in the same 20 runs, also the fastest of three |
| Fuzzing, five minutes each | limiter 18,201 runs, allocator 64,700, no failure |
| Native suites | release, AddressSanitizer + UBSan, ThreadSanitizer and fuzz presets pass |

Timing is thread CPU time on a desktop-class processor. It says nothing yet about an embedded flight computer. Judged on one try
instead of three, 18 of 80 runs went over the budget, and 6 of 40 of the version before the fallen-suit rule, most likely because of other work on the Mac. Method and full numbers:
[`step5_thruster_faults.md`](docs/specs/step5_thruster_faults.md) §11 and [`step5_fallen_suit.md`](docs/specs/step5_fallen_suit.md) §8.

[GitHub's checks](.github/workflows/checks.yml) run every suite on Linux and the native release build on macOS, but not the timing budget.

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
(cd native && ctest --preset release -j 8 -LE timing && ctest --preset release -L timing)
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
- Other work on the same machine can push a tick over budget, and it has not been tried on an embedded processor.
- A boot jet lost or shut off in the last 25 cm of a descent can land too hard: up to about 1.04 m/s for a 120 kg suit. This is
  behind the two worst flights above, and is being worked on.
- The ankles hold a shove of about 0.3 m/s ([spec](docs/specs/standing_balance.md)). Past that, or landing at a lean of about 17
  degrees, the suit falls over and switches itself off.
- A suit tipped that far whose controller keeps asking for most of its weight in thrust can skip along the floor. Three tests
  cover this and are marked as expected failures.
- The [fallen-suit rule](docs/specs/step5_fallen_suit.md) needs floor contact sensed all over the body: with the boots alone it never
  triggers, and a sensor stuck on can switch off a steeply banked suit in the air.
- The live stream still flies the simplified point-mass suit, so it refuses AI brains for now; viewers can watch.
- The 200 random fault flights above are not part of the test suite yet; the tests here cover chosen cases.
- Power and energy storage are not solved. The proposed battery would hold a hover for only seconds.

## Licence

Apache 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The three sheets in `docs/reference/` are
AI-generated design references.
