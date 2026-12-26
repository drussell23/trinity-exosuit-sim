"""The hub never blocks the simulation and keeps only the newest frames; the gate refuses bad intents."""
import math

import numpy as np
import pytest

from backend.sim3d.pilot import GoalKind
from backend.stream.client import intent
from backend.stream.hub import Frame, Hub, Subscription
from backend.stream.intents import IntentGate, TokenBucket

MS = 1_000_000


class FakeClock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now


def frames(n, start=1):
    return [Frame(i, i * 10 * MS, None, None) for i in range(start, start + n)]


def test_a_full_queue_drops_its_oldest_frames_and_counts_them_exactly():
    wakes = []
    subscription = Subscription(depth=4, period_ns=1, wake=lambda: wakes.append(1))
    for index, f in enumerate(frames(10)):
        subscription.offer(f, now_ns=index * 10)
    assert [f.number for f in subscription.take()] == [7, 8, 9, 10]
    assert subscription.dropped == 6
    assert len(wakes) == 1                      # woken once, when it went from empty to not


def test_a_subscriber_that_never_reads_holds_at_most_its_depth():
    clock, hub = FakeClock(), None
    hub = Hub(clock)
    stalled = hub.subscribe(depth=8, rate_hz=1e9, wake=lambda: None)
    for f in frames(20_000):
        clock.now += 10 * MS
        hub.publish(f)
    assert len(stalled._frames) == 8 and stalled.dropped == 20_000 - 8


@pytest.mark.parametrize("rate_hz", [15.0, 30.0, 60.0, 100.0])
def test_rate_caps_hold_the_average_from_a_100_hz_loop(rate_hz):
    clock = FakeClock()
    hub = Hub(clock)
    subscription = hub.subscribe(depth=100_000, rate_hz=rate_hz, wake=lambda: None)
    for f in frames(1000):                      # 10 s of control ticks
        clock.now += 10 * MS
        hub.publish(f)
    assert abs(len(subscription.take()) - rate_hz * 10) <= 1


def test_after_a_stall_the_schedule_restarts_instead_of_bursting():
    clock = FakeClock()
    subscription = Subscription(depth=1000, period_ns=round(1e9 / 60), wake=lambda: None)
    clock.now = 0
    subscription.offer(frames(1)[0], clock.now)
    clock.now = 5_000 * MS                      # five seconds with no frames offered
    sent = 0
    for f in frames(10, start=2):
        subscription.offer(f, clock.now)
        clock.now += 10 * MS
    sent = len(subscription.take()) - 1
    assert sent <= 6                            # 100 ms at 60 Hz: no catch-up burst of 300 frames


def test_a_wake_into_a_closed_event_loop_closes_the_subscription():
    def gone():
        raise RuntimeError("Event loop is closed")
    subscription = Subscription(depth=2, period_ns=1, wake=gone)
    subscription.offer(frames(1)[0], 0)
    assert subscription.closed
    subscription.offer(frames(1, start=2)[0], 10)
    assert [f.number for f in subscription.take()] == [1]


def test_close_all_tells_every_subscriber_why_and_publish_skips_them():
    hub = Hub(FakeClock())
    first, second = (hub.subscribe(4, 1e9, wake=lambda: None) for _ in range(2))
    hub.close_all("shutting down")
    hub.publish(frames(1)[0])
    assert {first.close_reason, second.close_reason} == {"shutting down"}
    assert first.take() == [] and second.take() == []
    hub.unsubscribe(first)
    assert hub.count == 1


def test_a_frame_is_encoded_once_per_form_however_many_subscribers_send_it():
    calls = []
    f = frames(1)[0]
    for _ in range(5):
        assert f.encoded("proto", lambda frame: calls.append("proto") or b"x") == b"x"
        assert f.encoded("json", lambda frame: calls.append("json") or "{}") == "{}"
    assert calls == ["proto", "json"]


ENVELOPE = {"min_altitude_m": 0.0, "max_altitude_m": 500.0}
LIMITS = {"max_per_s": 2.0, "burst": 3, "max_waypoint_range_m": 100.0}
HERE = np.array([10.0, 5.0, -10.0])


def gate(clock=None):
    return IntentGate(ENVELOPE, LIMITS, clock or (lambda: 0.0))


def test_each_kind_becomes_its_goal():
    g = gate(clock=iter(range(0, 1000, 10)).__next__)
    assert g.check(intent(1, hover={"altitude_m": 12.0}), HERE).altitude_m == 12.0
    assert g.check(intent(2, waypoint={"position_m": (50.0, 20.0, 30.0)}), HERE).position_m == (50.0, 20.0, 30.0)
    assert g.check(intent(3, land={}), HERE).kind is GoalKind.LAND
    assert g.check(intent(4, abort={"reason": "test"}), HERE).kind is GoalKind.ABORT


@pytest.mark.parametrize("message, reason", [
    (intent(1, hover={"altitude_m": math.nan}), "not a finite number"),
    (intent(1, hover={"altitude_m": math.inf}), "not a finite number"),
    (intent(1, hover={"altitude_m": -0.5}), "outside the envelope"),
    (intent(1, hover={"altitude_m": 500.5}), "outside the envelope"),
    (intent(1, waypoint={"position_m": (10.0, math.nan, 0.0)}), "non-finite"),
    (intent(1, waypoint={"position_m": (10.0 + 100.1, 5.0, -10.0)}), "over the 100.0 m limit"),
    (intent(1, waypoint={"position_m": (10.0, 600.0, -10.0)}), "outside the envelope"),
])
def test_bad_intents_are_refused_with_the_reason(message, reason):
    result = gate().check(message, HERE)
    assert isinstance(result, str) and reason in result


def test_an_intent_with_no_kind_is_refused():
    from backend.stream.messages import Intent
    assert "names no kind" in gate().check(Intent(sequence=1), HERE)


def test_sequences_must_increase_and_a_refused_intent_does_not_use_its_number():
    g = gate(clock=iter(range(0, 1000, 10)).__next__)
    assert isinstance(g.check(intent(5, hover={"altitude_m": -1.0}), HERE), str)
    assert not isinstance(g.check(intent(5, land={}), HERE), str)   # 5 is still free after the refusal
    assert "not after 5" in g.check(intent(5, land={}), HERE)
    assert "not after 5" in g.check(intent(4, land={}), HERE)


def test_a_flood_is_refused_beyond_the_burst_then_paced():
    now = [0.0]
    g = gate(clock=lambda: now[0])
    results = [g.check(intent(i, land={}), HERE) for i in range(1, 6)]
    assert [isinstance(r, str) for r in results] == [False, False, False, True, True]
    now[0] = 0.5                                 # 2 per second: one more token
    assert not isinstance(g.check(intent(6, land={}), HERE), str)
    assert isinstance(g.check(intent(7, land={}), HERE), str)


def test_the_token_bucket_never_saves_more_than_its_burst():
    now = [0.0]
    bucket = TokenBucket(rate_per_s=10.0, burst=2, clock=lambda: now[0])
    now[0] = 1000.0
    assert [bucket.take() for _ in range(3)] == [True, True, False]
