# Flight display

A read-only browser display for the simulated suit.

```bash
python scripts/serve_suit.py                                  # terminal 1, from the repo root
cd frontend/web && npm install && npm run serve               # terminal 2: http://localhost:8080
node --test tests/*.test.js                                   # tests, no npm install needed
```

## Live suit

`shared/suit-link.js` connects to the simulated suit (`scripts/serve_suit.py`): it
reads `/suit-stream/endpoint.json`, connects over WebSocket in proto3 JSON, and
turns each telemetry message into a view in the stream's frame and units. The link
is searching, connecting, live, stale or offline, always with a reason. It only
reads: it never steers.

The flight display (`hud/`, at `/`) shows only that view:

- **Primary flight display** (canvas): attitude with pitch ladder and roll scale,
  heading tape, speed tape, altitude tape with the envelope's ceiling and floor,
  the limiter's stopping altitude (amber bug, red when the margin is negative),
  the intent's target (violet bug) and vertical speed. Tape spans adapt to keep
  those in sight. With no data each instrument shows its failure flag.
- **Power, thermal, thrust**: battery against the failsafe floor, the hottest
  component against the limit, applied thrust against the maximum, and how much
  the limiter removed.
- **Safety limiter**: mode, verdict, and one chip per `Limit` in the stream's enum,
  lit while it acts. **Braking horizon**: the barrier, where a full brake would
  stop, the margin.
- **Intent** and **Trinity mind**: what the suit is flying and whether a brain
  sent it. An AI brain appears here once it flies the suit.
- **Events**: changes only (mode, limits, braking, intents, link), stamped with sim time.

Colours carry meaning only: cyan symbology, green nominal, amber caution, red
warning, violet for Trinity's mind.
