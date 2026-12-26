// js/suit-link.js with fakes for the network and the clock: node --test frontend/web/tests
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { SuitLink, suitView, limitNames, attitude } = require('../shared/suit-link.js');

const FRAME = { units: 'SI', up: [0, 1, 0], front: [0, 0, 1] };
const ENUMS = { Limit: { LIMIT_UNSPECIFIED: 0, LIMIT_MAX_THRUST: 1, LIMIT_SLEW: 3, LIMIT_TILT: 4 } };
const FACTS = { envelope_sha256: 'e1', model_sha256: 'm1', suit_spec_sha256: 's1' };
const HUD = { reconnect_initial_s: 0.25, reconnect_max_s: 8, stale_after_periods: 10, stale_min_s: 0.1 };

function doc(overrides) {
    return Object.assign({
        schema_version: 1,
        protocol: { package: 'exosuit.v1', version: 1 },
        websocket: { url: 'ws://127.0.0.1:5000/exosuit/v1', host: '127.0.0.1', port: 5000, path: '/exosuit/v1',
            subprotocols: { json: 'exosuit.v1.json', proto: 'exosuit.v1.proto' } },
        facts: FACTS, frame: FRAME, enums: ENUMS, envelope: {}, hud: HUD,
    }, overrides);
}

function hello(facts = FACTS, overrides = {}) {
    return Object.assign({ protocolVersion: 1, envelopeSha256: facts.envelope_sha256, modelSha256: facts.model_sha256,
        suitSpecSha256: facts.suit_spec_sha256, rateHz: 50, role: 'STREAM_ROLE_VIEWER' }, overrides);
}

function telemetry(frame = 7) {
    return {
        frame, simTimeNs: frame * 1e7,
        state: { simTimeS: 0.07, positionM: { x: 1, y: 12, z: 3 }, velocityMps: { x: 3, y: 4, z: 0 },
            onGround: false, attitude: { w: 1, x: 0, y: 0, z: 0 }, batterySoc: 0.8, maxTempC: 41 },
        safety: { verdict: 'VERDICT_LIMITED', mode: 'MODE_NOMINAL', limitsHitMask: (1 << 3) | (1 << 4),
            brakingToward: 'BARRIER_FLOOR', brakingMarginM: 2.5, stoppingAltitudeM: 9.5 },
        intent: { kind: 'INTENT_KIND_HOVER', sequence: 3 },
    };
}

class Clock {
    constructor() { this.pending = new Map(); this.next = 1; }
    set(fn, ms) { const id = this.next++; this.pending.set(id, { fn, ms }); return id; }
    clear(id) { this.pending.delete(id); }
    delays() { return [...this.pending.values()].map((t) => t.ms); }
    fire() { const timers = [...this.pending.values()]; this.pending.clear(); timers.forEach((t) => t.fn()); }
}

function harness({ documents, random = () => 1 }) {
    const sockets = [];
    class FakeSocket {
        constructor(url, protocols) { Object.assign(this, { url, protocols, sent: [], closed: null }); sockets.push(this); }
        send(data) { this.sent.push(JSON.parse(data)); }
        close(code, reason) { this.closed = { code, reason }; this.onclose && this.onclose({ code, reason }); }
        deliver(message) { this.onmessage({ data: JSON.stringify(message) }); }
        drop(code = 1006, reason = '') { this.onclose({ code, reason }); }
    }
    const queue = [...documents];
    const fetch = async () => {
        const next = queue.length > 1 ? queue.shift() : queue[0];
        return typeof next === 'number' ? { ok: false, status: next } : { ok: true, status: 200, json: async () => next };
    };
    const clock = new Clock();
    const link = new SuitLink({ discoveryUrl: '/suit-stream/endpoint.json', WebSocket: FakeSocket, fetch,
        timers: clock, random, pageHost: 'hud.local' });
    const states = [];
    const events = { telemetry: [], attestation: [] };
    link.addEventListener('state', (e) => states.push(e.detail));
    link.addEventListener('telemetry', (e) => events.telemetry.push(e.detail));
    link.addEventListener('attestation', (e) => events.attestation.push(e.detail));
    return { link, sockets, clock, states, events };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

async function live(h) {
    h.link.start();
    await settle();
    const socket = h.sockets.at(-1);
    socket.onopen();
    socket.deliver({ hello: hello() });
    socket.deliver({ telemetry: telemetry() });
    return socket;
}

test('a level suit reads heading 0 and no pitch or roll', () => {
    const a = attitude({ w: 1, x: 0, y: 0, z: 0 }, FRAME);
    assert.deepEqual([a.headingDeg, a.pitchDeg, a.rollDeg].map((v) => Math.abs(Math.round(v * 1e9) / 1e9)), [0, 0, 0]);
});

test('turning toward the suit\'s right is +90 degrees of heading', () => {
    // right = front x up = -x; a yaw of -90 degrees about up turns +z (front) to -x
    const h = Math.SQRT1_2;
    assert.ok(Math.abs(attitude({ w: h, x: 0, y: -h, z: 0 }, FRAME).headingDeg - 90) < 1e-9);
});

test('nose up is positive pitch; right side down is positive roll', () => {
    const t = Math.sin(Math.PI / 12);   // 30 degrees, as a half-angle quaternion
    const c = Math.cos(Math.PI / 12);
    // +30 degrees about the suit's right axis (front x up = -x) raises the front (+z) toward up (+y)
    const nose = attitude({ w: c, x: -t, y: 0, z: 0 }, FRAME);
    assert.ok(Math.abs(nose.pitchDeg - 30) < 1e-9 && Math.abs(nose.rollDeg) < 1e-9);
    // +30 degrees about the front axis (+z) takes the right side (-x) down to (-cos 30, -sin 30, 0)
    const bank = attitude({ w: c, x: 0, y: 0, z: t }, FRAME);
    assert.ok(Math.abs(bank.rollDeg - 30) < 1e-9 && Math.abs(bank.pitchDeg) < 1e-9);
});

test('the limit mask is read with the stream\'s own enum names, past 2^53 too', () => {
    assert.deepEqual(limitNames((1 << 3) | (1 << 4), ENUMS), ['LIMIT_SLEW', 'LIMIT_TILT']);
    assert.deepEqual(limitNames('18', ENUMS), ['LIMIT_MAX_THRUST', 'LIMIT_TILT']);   // 64-bit as a string
    assert.deepEqual(limitNames(0, ENUMS), []);
    assert.deepEqual(limitNames(1, ENUMS), []);                                     // bit 0: UNSPECIFIED, never shown
});

test('a telemetry message becomes the view in the stream\'s frame and units', () => {
    const view = suitView(telemetry(9007199254740993), doc());
    assert.equal(view.altitudeM, 12);
    assert.equal(view.speedMps, 5);
    assert.equal(view.climbMps, 4);
    assert.deepEqual(view.limits, ['LIMIT_SLEW', 'LIMIT_TILT']);
    assert.equal(typeof view.frame, 'bigint');
    assert.equal(suitView(Object.assign(telemetry(), { frame: '9007199254740993' }), doc()).frame, 9007199254740993n);
    assert.deepEqual(view.braking, { toward: 'BARRIER_FLOOR', marginM: 2.5, stoppingAltitudeM: 9.5 });
});

test('no stream running: searching, retried with backoff', async () => {
    const h = harness({ documents: [404] });
    h.link.start();
    await settle();
    assert.equal(h.link.state, 'searching');
    assert.match(h.link.reason, /not running/);
    assert.deepEqual(h.clock.delays(), [500]);            // bootstrap policy until a document arrives
    assert.equal(h.sockets.length, 0);
});

test('found: connects with the JSON subprotocol, subscribes as a viewer, goes live', async () => {
    const h = harness({ documents: [doc()] });
    const socket = await live(h);
    assert.equal(socket.url, 'ws://127.0.0.1:5000/exosuit/v1');
    assert.deepEqual(socket.protocols, ['exosuit.v1.json']);
    assert.deepEqual(socket.sent, [{ subscribe: { clientName: 'hud', role: 'STREAM_ROLE_VIEWER', maxRateHz: 0 } }]);
    assert.equal(h.link.state, 'live');
    assert.equal(h.events.telemetry.length, 1);
});

test('telemetry before the hello is not shown', async () => {
    const h = harness({ documents: [doc()] });
    h.link.start();
    await settle();
    h.sockets[0].deliver({ telemetry: telemetry() });
    assert.equal(h.events.telemetry.length, 0);
    assert.equal(h.link.state, 'connecting');
});

test('silent telemetry turns the link stale after the configured periods, and live again on the next frame', async () => {
    const h = harness({ documents: [doc()] });
    const socket = await live(h);
    assert.deepEqual(h.clock.delays(), [200]);             // 10 periods at 50 Hz
    h.clock.fire();
    assert.equal(h.link.state, 'stale');
    socket.deliver({ telemetry: telemetry(8) });
    assert.equal(h.link.state, 'live');
});

test('the server\'s reason is kept when it closes the stream, and the link retries', async () => {
    const h = harness({ documents: [doc()] });
    const socket = await live(h);
    socket.deliver({ closed: { reason: 'the suit stream is shutting down' } });
    socket.drop(1000, '');
    assert.equal(h.link.state, 'offline');
    assert.equal(h.link.reason, 'the suit stream is shutting down');
    assert.deepEqual(h.clock.delays(), [250]);             // the stream's own policy; attempt 0
});

test('backoff doubles with full jitter up to the cap, and resets after a hello', async () => {
    const h = harness({ documents: [doc()], random: () => 1 });
    h.link.start();
    await settle();
    const delays = [];
    for (let i = 0; i < 7; i += 1) {
        h.sockets.at(-1).drop();
        delays.push(...h.clock.delays());
        h.clock.fire();
        await settle();
    }
    assert.deepEqual(delays, [250, 500, 1000, 2000, 4000, 8000, 8000]);
    h.sockets.at(-1).onopen();
    h.sockets.at(-1).deliver({ hello: hello() });
    h.sockets.at(-1).drop();
    assert.ok(h.clock.delays().includes(250));
    const low = harness({ documents: [doc()], random: () => 0 });
    low.link.start();
    await settle();
    low.sockets[0].drop();
    assert.deepEqual(low.clock.delays(), [250]);           // never below the initial delay
});

test('a different suit on reconnect raises attestation', async () => {
    const changed = { envelope_sha256: 'e2', model_sha256: 'm1', suit_spec_sha256: 's1' };
    const h = harness({ documents: [doc(), doc({ facts: changed })] });
    const socket = await live(h);
    socket.drop();
    h.clock.fire();
    await settle();
    h.sockets.at(-1).onopen();
    h.sockets.at(-1).deliver({ hello: hello(changed) });
    assert.equal(h.events.attestation.length, 1);
    assert.equal(h.events.attestation[0].after.envelope_sha256, 'e2');
});

test('a stream that is not the documented one is refused, then the document is read again', async () => {
    const h = harness({ documents: [doc()] });
    h.link.start();
    await settle();
    const socket = h.sockets[0];
    socket.onopen();
    socket.deliver({ hello: hello({ envelope_sha256: 'other', model_sha256: 'm1', suit_spec_sha256: 's1' }) });
    assert.equal(socket.closed.code, 1000);
    assert.equal(h.link.state, 'offline');
    assert.match(h.link.reason, /not the one the discovery document describes/);
    assert.equal(h.events.telemetry.length, 0);
});

test('another protocol version is refused', async () => {
    const h = harness({ documents: [doc()] });
    h.link.start();
    await settle();
    h.sockets[0].onopen();
    h.sockets[0].deliver({ hello: hello(FACTS, { protocolVersion: 2 }) });
    assert.equal(h.sockets[0].closed.code, 1002);
    assert.match(h.sockets[0].closed.reason, /protocol 2 is not 1/);
});

test('a document from another schema, or without a JSON endpoint, is not used', async () => {
    for (const bad of [doc({ schema_version: 2 }), doc({ websocket: null })]) {
        const h = harness({ documents: [bad] });
        h.link.start();
        await settle();
        assert.equal(h.sockets.length, 0);
        assert.equal(h.link.state, 'searching');
    }
});

test('a wildcard bind is reached at the page\'s own host', async () => {
    const wildcard = doc();
    wildcard.websocket = Object.assign({}, wildcard.websocket, { host: '0.0.0.0', url: 'ws://0.0.0.0:5000/exosuit/v1' });
    const h = harness({ documents: [wildcard] });
    h.link.start();
    await settle();
    assert.equal(h.sockets[0].url, 'ws://hud.local:5000/exosuit/v1');
});

test('stop closes the socket, cancels every timer and stays down', async () => {
    const h = harness({ documents: [doc()] });
    const socket = await live(h);
    h.link.stop();
    assert.deepEqual(socket.closed, { code: 1000, reason: 'the HUD closed the link' });
    assert.deepEqual(h.clock.delays(), []);
    assert.equal(h.link.state, 'offline');
    assert.equal(h.sockets.length, 1);
});

test('a late close from a replaced socket does not disturb the new connection', async () => {
    const h = harness({ documents: [doc()] });
    const first = await live(h);
    h.link.stop();
    h.link.start();
    await settle();
    const second = h.sockets.at(-1);
    assert.notEqual(second, first);
    first.onclose({ code: 1006, reason: '' });        // the browser delivers the old socket's close late
    assert.equal(h.link.socket, second);
    assert.deepEqual(h.clock.delays(), []);           // no retry scheduled: nothing was lost
});

test('a fast stream is not called stale for a pause shorter than the floor', async () => {
    const h = harness({ documents: [doc({ hud: Object.assign({}, HUD, { stale_min_s: 0.5 }) })] });
    const socket = await live(h);
    socket.deliver({ hello: hello(FACTS, { rateHz: 100 }) });   // 10 periods at 100 Hz would be 100 ms
    socket.deliver({ telemetry: telemetry(9) });
    assert.deepEqual(h.clock.delays(), [500]);
});
