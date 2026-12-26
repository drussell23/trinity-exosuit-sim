// panels.js -- the HUD's panels: header, power and thermal, thrust, limiter, braking, intent, mind, events.
//
// Each element is found by its data-field. Every level (ok, caution, warning) comes from
// the envelope or the limiter itself, never from a threshold chosen here; the limit chips
// are built from the stream's own Limit enum, so a new limit appears without a HUD change.
// The event log records changes only: mode, newly active limits, the braking margin going
// negative, a new intent, the link's state.

(function (root, factory) {
    const api = factory(typeof require === 'function' ? require('./format.js') : root.HudFormat);
    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    } else {
        root.HudPanels = api;
    }
})(typeof self !== 'undefined' ? self : this, function (F) {
    'use strict';

    const EVENT_LIMIT = 40;   // log entries kept on screen
    const MODE_LEVEL = Object.freeze({ MODE_NOMINAL: 'ok', MODE_FAILSAFE: 'caution' });   // any other mode: warning


    // One panel set: its root element, the document that makes its elements, and what it has seen.
    function createPanels(root, documentRef) {
        const p = {
            root,
            doc: documentRef || root.ownerDocument,
            state: { stream: null, mode: null, limits: new Set(), negative: false, intent: null },
        };
        return {
            setStream: (stream, hello) => setStream(p, stream, hello),
            setLink: (linkState, reason, simTimeS) => setLink(p, linkState, reason, simTimeS),
            update: (view) => update(p, view),
            log: (text, level, simTimeS) => log(p, text, level, simTimeS),
        };
    }

    function field(p, name) {
        return p.root.querySelector(`[data-field="${name}"]`);
    }

    function put(p, name, value, level) {
        const el = field(p, name);
        if (el) {
            el.textContent = value;
            if (level !== undefined) {
                el.dataset.level = level || '';
            }
        }
    }

    function gauge(p, name, fraction, limitFraction, level) {
        const el = p.root.querySelector(`[data-gauge="${name}"]`);
        if (!el) {
            return;
        }
        const fill = el.querySelector('.fill');
        const limit = el.querySelector('.limit');
        const known = F.known(fraction);
        fill.style.width = known ? `${100 * Math.min(1, Math.max(0, fraction))}%` : '0%';
        limit.style.left = F.known(limitFraction) ? `${100 * limitFraction}%` : '';
        limit.hidden = !F.known(limitFraction);
        el.dataset.level = known ? level || 'ok' : 'none';
    }

    function log(p, text, level, simTimeS) {
        const list = field(p, 'events');
        if (!list) {
            return;
        }
        const item = p.doc.createElement('li');
        item.dataset.level = level || '';
        const time = p.doc.createElement('time');
        time.textContent = F.clock(simTimeS);
        const body = p.doc.createElement('span');
        body.textContent = text;
        item.appendChild(time);
        item.appendChild(body);
        list.insertBefore(item, list.firstChild);
        while (list.children.length > EVENT_LIMIT) {
            list.removeChild(list.lastChild);
        }
    }

    function chips(p, stream) {
        const holder = field(p, 'limits');
        if (!holder) {
            return;
        }
        holder.textContent = '';
        Object.entries((stream.enums && stream.enums.Limit) || {})
            .filter(([, number]) => number > 0)
            .sort((a, b) => a[1] - b[1])
            .forEach(([name]) => {
                const chip = p.doc.createElement('span');
                chip.className = 'chip';
                chip.dataset.limit = name;
                chip.textContent = F.enumLabel(name, 'Limit');
                holder.appendChild(chip);
            });
    }

    function setStream(p, stream, hello) {
        p.state.stream = stream;
        chips(p, stream);
        put(p, 'rate', hello ? `${F.fixed(hello.rateHz, 0)} Hz` : F.DASH);
        put(p, 'envelope-hash', F.shortHash(stream.facts.envelope_sha256));
        put(p, 'model-hash', F.shortHash(stream.facts.model_sha256));
        const envelope = stream.envelope || {};
        put(p, 'battery-caption', `failsafe at ${F.percent(envelope.min_battery_soc)}`);
        put(p, 'temp-caption', `failsafe at ${F.fixed(envelope.max_temp_c, 0)} °C`);
        put(p, 'thrust-caption', `max ${F.fixed(envelope.max_thrust_n, 0)} N`);
        put(p, 'ceiling', `${F.fixed(envelope.max_altitude_m, 0)} m`);
        put(p, 'floor', `${F.fixed(envelope.min_altitude_m, 0)} m`);
    }

    function setLink(p, linkState, reason, simTimeS) {
        const pill = field(p, 'link');
        if (pill) {
            pill.dataset.state = linkState;
            pill.title = reason || '';
        }
        put(p, 'link-text', linkState.toUpperCase());
        put(p, 'link-reason', reason || '');
        const overlay = field(p, 'overlay');
        if (overlay) {
            overlay.hidden = linkState === 'live' || linkState === 'stale';
        }
        log(p, `Link ${linkState}${reason ? `: ${reason}` : ''}`, linkState === 'live' ? 'ok' : 'caution', simTimeS);
    }

    function power(p, view, envelope) {
        const lowBattery = view.batterySoc <= envelope.min_battery_soc;
        put(p, 'battery', F.percent(view.batterySoc), lowBattery ? 'warning' : 'ok');
        gauge(p, 'battery', view.batterySoc, envelope.min_battery_soc, lowBattery ? 'warning' : 'ok');
        const hot = view.maxTempC >= envelope.max_temp_c;
        put(p, 'temp', `${F.fixed(view.maxTempC, 1)} °C`, hot ? 'warning' : 'ok');
        gauge(p, 'temp', view.maxTempC / envelope.max_temp_c, null, hot ? 'warning' : 'ok');
        const clamped = view.clampedThrustN > 0;
        put(p, 'thrust', `${F.fixed(view.thrustN, 0)} N`, clamped ? 'caution' : 'ok');
        gauge(p, 'thrust', view.thrustN / envelope.max_thrust_n, null, clamped ? 'caution' : 'ok');
        put(p, 'clamp', clamped ? `limiter removed ${F.fixed(view.clampedThrustN, 0)} N` : 'as commanded',
            clamped ? 'caution' : '');
    }

    function limiter(p, view) {
        put(p, 'mode', F.enumLabel(view.mode, 'Mode'), MODE_LEVEL[view.mode] || 'warning');
        put(p, 'verdict', F.enumLabel(view.verdict, 'Verdict'));
        const active = new Set(view.limits);
        p.root.querySelectorAll('[data-limit]').forEach((chip) => {
            chip.dataset.active = active.has(chip.dataset.limit) ? 'true' : 'false';
        });
        const toward = view.braking.toward;
        const horizon = toward && toward !== 'BARRIER_UNSPECIFIED';
        put(p, 'braking-toward', horizon ? F.enumLabel(toward, 'Barrier') : 'no horizon');
        put(p, 'stopping', horizon ? `${F.fixed(view.braking.stoppingAltitudeM, 1)} m` : F.DASH);
        put(p, 'margin', horizon ? `${F.signed(view.braking.marginM, 1)} m` : F.DASH,
            horizon && view.braking.marginM < 0 ? 'warning' : 'ok');
    }

    function flight(p, view) {
        put(p, 'clock', F.clock(view.simTimeS));
        put(p, 'frame', view.frame.toString());
        put(p, 'position', F.vector(view.positionM, 1));
        put(p, 'ground', view.onGround ? 'on ground' : 'airborne');
        const intent = view.intent;
        const fromBrain = intent.sequence > 0n;
        put(p, 'intent-kind', F.enumLabel(intent.kind, 'IntentKind'), fromBrain ? 'mind' : '');
        put(p, 'intent-target', intent.targetM ? `${F.vector(intent.targetM, 1)} m` : F.DASH);
        put(p, 'intent-source', fromBrain ? `brain intent #${intent.sequence}` : "the suit's own choice");
        put(p, 'mind-status', fromBrain ? `Flying brain intent #${intent.sequence}` : 'No brain intent received',
            fromBrain ? 'mind' : '');
    }

    function events(p, view) {
        if (view.mode !== p.state.mode) {
            log(p, `Limiter ${F.enumLabel(view.mode, 'Mode')}`, MODE_LEVEL[view.mode] || 'warning', view.simTimeS);
            p.state.mode = view.mode;
        }
        const fresh = view.limits.filter((name) => !p.state.limits.has(name));
        if (fresh.length) {
            log(p, `Limit acting: ${fresh.map((name) => F.enumLabel(name, 'Limit')).join(', ')}`, 'caution', view.simTimeS);
        }
        p.state.limits = new Set(view.limits);
        const negative = view.braking.marginM < 0;
        if (negative && !p.state.negative) {
            log(p, `Braking barrier acting: ${F.enumLabel(view.braking.toward, 'Barrier')}`, 'warning', view.simTimeS);
        }
        p.state.negative = negative;
        const intent = `${view.intent.sequence}|${view.intent.kind}`;
        if (intent !== p.state.intent) {
            log(p, `Intent ${F.enumLabel(view.intent.kind, 'IntentKind')}${view.intent.sequence > 0n ? ` #${view.intent.sequence}` : ''}`,
                view.intent.sequence > 0n ? 'mind' : '', view.simTimeS);
            p.state.intent = intent;
        }
    }

    function update(p, view) {
        if (!p.state.stream) {
            return;
        }
        power(p, view, p.state.stream.envelope || {});
        limiter(p, view);
        flight(p, view);
        events(p, view);
    }

    return { createPanels, EVENT_LIMIT };
});
