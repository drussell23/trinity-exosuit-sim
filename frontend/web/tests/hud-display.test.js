// The flight display (hud/): formatting, instrument geometry, the canvas without data, and the panels.
// node --test frontend/web/tests/hud-display.test.js
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const F = require('../hud/js/format.js');
const P = require('../hud/js/pfd.js');
const { createPanels, EVENT_LIMIT } = require('../hud/js/panels.js');
const { suitView } = require('../shared/suit-link.js');

const ENVELOPE = { min_battery_soc: 0.15, max_temp_c: 85, max_thrust_n: 2000, max_altitude_m: 500, min_altitude_m: 0 };
const STREAM = {
    frame: { units: 'SI', up: [0, 1, 0], front: [0, 0, 1] },
    enums: { Limit: { LIMIT_UNSPECIFIED: 0, LIMIT_MAX_THRUST: 1, LIMIT_SLEW: 3, LIMIT_TILT: 4 } },
    envelope: ENVELOPE,
    facts: { envelope_sha256: '32f6887084d3', model_sha256: '12015162abcd', suit_spec_sha256: 's' },
};

function telemetry(over = {}) {
    const t = {
        frame: 10, state: { simTimeS: 12.5, positionM: { x: 6, y: 16, z: 4 }, velocityMps: { x: 0, y: 0, z: 0 },
            onGround: false, attitude: { w: 1, x: 0, y: 0, z: 0 }, batterySoc: 0.9, maxTempC: 40 },
        safety: { thrustN: { x: 0, y: 980, z: 0 }, verdict: 'VERDICT_PASSED', mode: 'MODE_NOMINAL', limitsHitMask: 0,
            brakingToward: 'BARRIER_FLOOR', brakingMarginM: 16.2, stoppingAltitudeM: 16.2, clampedThrustDeltaN: 0 },
        intent: { kind: 'INTENT_KIND_WAYPOINT', sequence: 2, targetM: { x: 6, y: 16, z: 4 } },
    };
    return Object.assign(t, over);
}

const view = (over) => suitView(telemetry(over), STREAM);

test('missing numbers are dashes, never zeros', () => {
    for (const bad of [null, undefined, NaN, Infinity, 'x']) {
        assert.equal(F.fixed(bad, 1), F.DASH);
        assert.equal(F.percent(bad), F.DASH);
        assert.equal(F.heading(bad), F.DASH);
    }
    assert.equal(F.fixed(0, 1), '0.0');
    assert.equal(F.fixed(-0.02, 1), '0.0');            // no negative zero
    assert.equal(F.fixed(-0.5, 1), '-0.5');
});

test('headings read 000-359, and a hair under 360 is 000', () => {
    assert.equal(F.heading(0), '000');
    assert.equal(F.heading(359.6), '000');
    assert.equal(F.heading(90.4), '090');
});

test('signs, clock and hashes', () => {
    assert.equal(F.signed(16.2, 1), '+16.2');
    assert.equal(F.signed(-0.5, 1), '−0.5');
    assert.equal(F.signed(-0.01, 1), '0.0');           // no negative zero
    assert.equal(F.clock(73.25), 'T+01:13.3');
    assert.equal(F.shortHash('32f6887084d3'), '32f68870…');
});

test('enum labels drop the enum\'s own prefix', () => {
    assert.equal(F.enumPrefix('IntentKind'), 'INTENT_KIND_');
    assert.equal(F.enumLabel('INTENT_KIND_WAYPOINT', 'IntentKind'), 'WAYPOINT');
    assert.equal(F.enumLabel('MODE_FAILSAFE_LATCHED', 'Mode'), 'FAILSAFE LATCHED');
    assert.equal(F.enumLabel('LIMIT_INVALID_TELEMETRY', 'Limit'), 'INVALID TELEMETRY');
    assert.equal(F.enumLabel('OTHER_THING', 'Mode'), 'OTHER THING');   // not this enum's: shown whole
    assert.equal(F.enumLabel(''), F.DASH);
});

test('tape steps are 1, 2 or 5 times a power of ten, about the asked count per span', () => {
    assert.equal(P.niceStep(30, 8), 5);
    assert.equal(P.niceStep(100, 8), 20);
    assert.equal(P.niceStep(7, 8), 1);
    assert.equal(P.niceStep(0.3, 8), 0.05);
    assert.deepEqual(P.ticks(16.2, 10, 5), [15, 20]);
    assert.deepEqual(P.ticks(0, 4, 1), [-2, -1, 0, 1, 2]);
});

test('the altitude tape widens to keep the stopping point and the target in sight', () => {
    const level = view();
    assert.equal(P.altitudeSpan(level, P.STYLE), P.STYLE.altitudeMinSpanM);
    const far = view({ intent: { kind: 'INTENT_KIND_HOVER', sequence: 3, targetM: { x: 0, y: 116, z: 0 } } });
    const span = P.altitudeSpan(far, P.STYLE);
    assert.ok(span / 2 >= 100, span);                   // the target, 100 m above, is on the tape
    assert.equal(P.follow(null, 40, 0.1), 40);
    assert.equal(P.follow(30, 40, 0.5), 35);
});

test('vertical speed shows a direction only when there is one to show', () => {
    assert.equal(P.verticalSpeed(0.02), '0.0 m/s');
    assert.equal(P.verticalSpeed(-0.04), '0.0 m/s');
    assert.equal(P.verticalSpeed(1.26), '▲ 1.3 m/s');
    assert.equal(P.verticalSpeed(-2), '▼ 2.0 m/s');
});

function recordingCanvas() {
    const calls = [];
    const ctx = new Proxy({}, {
        get: (target, key) => (key in target ? target[key] : (...args) => calls.push([key, ...args])),
        set: (target, key, value) => { target[key] = value; return true; },
    });
    return { calls, canvas: { clientWidth: 1200, clientHeight: 800, width: 0, height: 0, getContext: () => ctx } };
}

test('without data every instrument shows its failure flag and no number', () => {
    const { calls, canvas } = recordingCanvas();
    P.createPfd(canvas).draw(null);
    const texts = calls.filter((c) => c[0] === 'fillText').map((c) => c[1]);
    assert.deepEqual(texts.sort(), ['ALT', 'ATT', 'HDG', 'SPD']);
    assert.equal(canvas.width, 1200);
});

test('with data it draws the instruments, readouts from the view', () => {
    const { calls, canvas } = recordingCanvas();
    const pfd = P.createPfd(canvas);
    pfd.setDoc(STREAM);
    pfd.draw(view());
    const texts = calls.filter((c) => c[0] === 'fillText').map((c) => c[1]);
    assert.ok(texts.includes('16.0'), texts);           // the altitude readout
    assert.ok(!texts.includes('15') && texts.includes('20'), texts);   // 15 is under the 16.0 box; 20 is clear of it
    assert.ok(texts.includes('0.0'));                   // the speed readout
    assert.ok(texts.includes('000'));                   // the heading readout
    assert.ok(texts.includes('0.0 m/s'));               // vertical speed
    assert.ok(!texts.some((t) => /NaN|undefined/.test(String(t))));
});

// ---- panels, on a minimal DOM ----
function dom() {
    const nodes = [];
    const make = (tag, attrs = {}) => {
        const node = { tagName: tag, textContent: '', title: '', hidden: false, className: '', style: {},
            dataset: Object.assign({}, attrs.dataset), children: [] };
        node.appendChild = (child) => { node.children.push(child); nodes.push(child); return child; };
        node.insertBefore = (child, before) => {
            node.children.splice(Math.max(0, node.children.indexOf(before)), 0, child);
            nodes.push(child);
            return child;
        };
        node.removeChild = (child) => node.children.splice(node.children.indexOf(child), 1);
        Object.defineProperty(node, 'firstChild', { get: () => node.children[0] || null });
        Object.defineProperty(node, 'lastChild', { get: () => node.children.at(-1) || null });
        node.querySelector = (sel) => find(sel, [node, ...nodes])[0] || null;
        return node;
    };
    const find = (selector, pool) => {
        const field = /^\[data-field="([^"]+)"\]$/.exec(selector);
        const gauge = /^\[data-gauge="([^"]+)"\]$/.exec(selector);
        if (field) return pool.filter((n) => n.dataset.field === field[1]);
        if (gauge) return pool.filter((n) => n.dataset.gauge === gauge[1]);
        if (selector === '.fill' || selector === '.limit') return pool.filter((n) => n.className === selector.slice(1));
        if (selector === '[data-limit]') return pool.filter((n) => n.dataset.limit);
        return [];
    };
    const root = make('div');
    const fields = ['link', 'link-text', 'link-reason', 'overlay', 'rate', 'envelope-hash', 'model-hash', 'battery',
        'battery-caption', 'temp', 'temp-caption', 'thrust', 'thrust-caption', 'clamp', 'ceiling', 'floor', 'mode',
        'verdict', 'limits', 'braking-toward', 'stopping', 'margin', 'clock', 'frame', 'position', 'ground',
        'intent-kind', 'intent-target', 'intent-source', 'mind-status', 'events'];
    fields.forEach((name) => root.appendChild(make('div', { dataset: { field: name } })));
    for (const name of ['battery', 'temp', 'thrust']) {
        const g = root.appendChild(make('div', { dataset: { gauge: name } }));
        g.querySelector = (sel) => (sel === '.fill' ? g.fill : g.limit);
        g.fill = make('div');
        g.limit = make('div');
    }
    root.querySelectorAll = (sel) => find(sel, nodes);
    const documentRef = { createElement: (tag) => make(tag) };
    const get = (name) => nodes.find((n) => n.dataset.field === name);
    const gaugeOf = (name) => nodes.find((n) => n.dataset.gauge === name);
    return { root, documentRef, get, gaugeOf };
}

function ready() {
    const d = dom();
    const panels = createPanels(d.root, d.documentRef);
    panels.setStream(STREAM, { rateHz: 60 });
    return Object.assign(d, { panels });
}

test('the stream sets the header, captions and one chip per limit, in enum order', () => {
    const d = ready();
    assert.equal(d.get('rate').textContent, '60 Hz');
    assert.equal(d.get('envelope-hash').textContent, '32f68870…');
    assert.equal(d.get('battery-caption').textContent, 'failsafe at 15%');
    assert.equal(d.get('thrust-caption').textContent, 'max 2000 N');
    assert.deepEqual(d.get('limits').children.map((c) => c.textContent), ['MAX THRUST', 'SLEW', 'TILT']);
});

test('a nominal hover reads true values with ok levels', () => {
    const d = ready();
    d.panels.update(view());
    assert.equal(d.get('battery').textContent, '90%');
    assert.equal(d.get('temp').textContent, '40.0 °C');
    assert.equal(d.get('thrust').textContent, '980 N');
    assert.equal(d.get('mode').textContent, 'NOMINAL');
    assert.equal(d.get('mode').dataset.level, 'ok');
    assert.equal(d.get('margin').textContent, '+16.2 m');
    assert.equal(d.get('intent-kind').textContent, 'WAYPOINT');
    assert.equal(d.get('intent-source').textContent, 'brain intent #2');
    assert.equal(d.get('position').textContent, '6.0 16.0 4.0');
    assert.equal(d.gaugeOf('battery').fill.style.width, '90%');
    assert.equal(d.gaugeOf('battery').limit.style.left, '15%');
});

test('levels come from the envelope and the limiter', () => {
    const d = ready();
    d.panels.update(view({
        state: Object.assign(telemetry().state, { batterySoc: 0.15, maxTempC: 85 }),
        safety: Object.assign(telemetry().safety, { mode: 'MODE_FAILSAFE_LATCHED', clampedThrustDeltaN: 120,
            limitsHitMask: 1 << 3, brakingMarginM: -0.4 }),
    }));
    assert.equal(d.get('battery').dataset.level, 'warning');
    assert.equal(d.get('temp').dataset.level, 'warning');
    assert.equal(d.get('thrust').dataset.level, 'caution');
    assert.equal(d.get('clamp').textContent, 'limiter removed 120 N');
    assert.equal(d.get('mode').dataset.level, 'warning');
    assert.equal(d.get('margin').dataset.level, 'warning');
    const chips = d.get('limits').children;
    assert.deepEqual(chips.map((c) => c.dataset.active), ['false', 'true', 'false']);
});

test('the suit\'s own goal is not credited to a brain', () => {
    const d = ready();
    d.panels.update(view({ intent: { kind: 'INTENT_KIND_PARKED', sequence: 0 } }));
    assert.equal(d.get('intent-source').textContent, "the suit's own choice");
    assert.equal(d.get('mind-status').textContent, 'No brain intent received');
    assert.equal(d.get('intent-target').textContent, F.DASH);
});

test('the event log records changes once each, newest first, and stays bounded', () => {
    const d = ready();
    d.panels.update(view());
    d.panels.update(view());
    const slew = Object.assign(telemetry().safety, { limitsHitMask: 1 << 3 });
    d.panels.update(view({ safety: slew }));
    d.panels.update(view({ safety: slew }));
    const texts = d.get('events').children.map((li) => li.children[1].textContent);
    assert.deepEqual(texts, ['Limit acting: SLEW', 'Intent WAYPOINT #2', 'Limiter NOMINAL']);
    for (let i = 0; i < EVENT_LIMIT + 10; i += 1) {
        d.panels.log(`event ${i}`, '', i);
    }
    assert.equal(d.get('events').children.length, EVENT_LIMIT);
});

test('without live data the overlay shows the reason', () => {
    const d = ready();
    d.panels.setLink('offline', 'the suit stream is not running', null);
    assert.equal(d.get('overlay').hidden, false);
    assert.equal(d.get('link-reason').textContent, 'the suit stream is not running');
    assert.equal(d.get('link').dataset.state, 'offline');
    d.panels.setLink('live', '', 1);
    assert.equal(d.get('overlay').hidden, true);
});
