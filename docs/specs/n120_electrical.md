# N-120 electrical system (PROPOSED)

Status: **proposed**. N-120 has no electrical hardware yet. Every cell, load, wire gauge and position
below is an assumption written into `config/suit_electrical.yaml`, checked by `backend/electrical`, and
drawn by `scripts/draw_electrical.py`. Nothing here is a measurement. The flight physics never reads it
(a test holds that), so the layout can change without touching a single flight.

```bash
cd backend/electrical && python -m pytest -q            # the design holds together
python scripts/draw_electrical.py                       # figures in docs/specs/fig (refused if any check fails)
python scripts/view_suit_3d.py --wiring                 # the harness on the 3D suit (key 6 toggles it)
```

## What goes where

![layout](fig/n120_electrical_layout.png)

| Part | Where | Why there |
|---|---|---|
| Main pack, 6S2P 21700 | Torso back, high (y 1.20 m) | Mass near the centre of mass, off the spine, shortest feed to the PDU |
| Backup pack, 2S1P | Torso back, left of the PDU | Separate cells, so a main-pack fault still leaves the safety rail |
| PDU (contactor, fuses, rails) | Torso back, at the waist | Every branch fans out from one point: legs down, arms up |
| Limiter (safety computer) | Torso back, right of the PDU | Next to the PDU and the e-stop relay; short power, central CAN hub |
| Brain | Torso back, upper | Below the radio, away from the pack's heat |
| Radio | Torso back, top | Clear sky view over the shoulders |
| BMS | On the main pack | Cell taps stay short |
| IMU A / IMU B | Torso back, either side of the spine | Two separate units, each on its own SPI link to the limiter |
| E-stop buttons | Chest front, both wrists | Reachable by either hand with the other one disabled |
| Boot nodes | Shins | Next to the boot turbines' pumps, valves and igniters |
| Palm nodes | Forearms | Next to the palm turbines |

Cables run from part to part through clips on the shell and through the joints. A cable through a joint
is offset from the joint's axis, and it carries a service loop: its distance from each axis times the
joint's range times 1.5 (at least 2 cm), so a full swing never pulls it tight. Each end adds 5 cm for
termination. The checks keep every part at least 2 mm off its segment's body capsule, and every cable at
most 5 mm into one.

## Power

![power](fig/n120_electrical_power.png)

| | Value |
|---|---|
| Main pack | 6S2P, 21.6 V nominal, 18.0 V empty, 194.4 Wh, 60 A, 1.14 kg |
| Backup pack | 2S1P, 7.2 V, 32.4 Wh, feeds only the safety rail through an ideal-diode OR |
| Rails | r12 (92 %), r5 (88 %), safety 5 V (88 %), node converters 92 % |
| Budget | 214 W nominal, 724 W peak (converter losses included) |
| Pack feed | AWG 10, two parallel pairs, 40.2 A peak against 66 A ampacity, 60 A fuse |

Each branch is checked at the pack's lowest voltage (18 V) and the branch's peak load:

- the fuse is at least 1.25 times the peak and no more than the wire's ampacity;
- the round-trip voltage drop is at most 3 %.

| Branch | Wire | Length | Peak | Fuse | Ampacity | Drop |
|---|---|---|---|---|---|---|
| Leg (each) | AWG 14 | 1.36 m | 11.1 A | 15 A | 17 A | 1.4 % |
| Arm (each) | AWG 18 | 1.65 m | 7.6 A | 10 A | 10 A | 2.9 % (the tightest) |
| Brain | AWG 20 | 0.51 m | 2.1 A | 3 A | 7.5 A | 0.4 % |

Energy:
- **Reserve.** The limiter's 15 % battery floor (`safety_envelope.yaml`) leaves 29.2 Wh. The worst failsafe descent, 500 m at 2 m/s, is 250 s. At nominal draw (214.4 W), with a 1.25 margin, that needs 18.6 Wh. The check uses nominal draw (`analysis.py:202`). At the all-at-once peak (723.8 W) the same descent would need 62.8 Wh, a 32.3 % floor; a real descent's draw lies between the two and is not yet measured.
- **Holdup.** The backup pack holds 32.4 Wh. The safety rail needs 0.38 Wh for 300 s.

## Data and the e-stop

![data](fig/n120_electrical_data.png)

The brain never talks to a thruster. Its only bus (can_brain) ends at the limiter, and the limiter alone
drives can_legs and can_arms. A graph check removes the limiter and confirms the brain then reaches no
thruster node. This matches the rule in software, where every thrust command passes the native limiter.

| Bus | Members | Rate | Length (limit) |
|---|---|---|---|
| can_brain | brain, limiter, BMS | 2 Mbit/s | 1.3 m (20 m) |
| can_legs | limiter, both boot nodes | 5 Mbit/s | 4.3 m (8 m) |
| can_arms | limiter, both palm nodes | 5 Mbit/s | 5.2 m (8 m) |
| spi_imu_a / b | one IMU each, to the limiter | 8 Mbit/s | 0.4 / 0.5 m |
| eth_radio | radio, brain | 100 Mbit/s | 0.2 m |

The e-stop is hard-wired and has no software in it. It is a normally closed series loop (PDU, chest, left
wrist, right wrist) on 9.0 m of AWG 22, and it holds the fuel-valve relay's coil. Pressing any button,
or a break anywhere in the wire, opens the loop, and the valves close. At 0.15 A, the coil sees 11.93 of
the rail's 12 V, well over its 75 % pickup. The limiter senses the loop but sits outside it, and so does
every computer.

## Budget and mass

![budget](fig/n120_electrical_budget.png)

The harness adds about 3.26 kg: the packs 1.33 kg, the parts 1.62 kg and the wiring 0.31 kg.

## Assumptions to replace with measurements

- Turbine pump, valve, igniter and servo powers are placeholders sized for small kerosene turbines.
- Cell figures are generic 21700 high-drain values. Ampacity is chassis wiring at 105 °C insulation, with no bundle derating.
- Positions are on the rest-pose shell. They are not checked against the Blender plates' inner faces.
- Nothing models connector resistance, temperature rise, EMI, or CAN termination and stub lengths beyond chain length.
