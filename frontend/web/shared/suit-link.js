// suit-link.js -- the HUD's live link to the simulated suit (backend/stream over WebSocket).
//
// Display only: it reads telemetry and never steers. Everything it needs comes
// from the stream itself, nothing is hard-coded here:
// - where to connect, from the discovery document the running stream publishes
//   (scripts/serve_suit.py -> build/stream/endpoint.json, served by server.js),
//   fetched again before every connection, so a restarted stream on a new port
//   is found;
// - how to read it: the frame (up axis, the suit's front), every enum's names,
//   the envelope and the reconnect / staleness policy, all from that document;
// - what is flying: StreamHello's digests. A hello that disagrees with the
//   document marks the document stale; one that differs from the last
//   connection's raises 'attestation' (the suit, its limits or its model changed);
//   one that disagrees with the document is refused, and the document read again.
// States: searching (no document yet), connecting, live, stale (connected but
// telemetry silent for hud.stale_after_periods granted periods, and at least
// hud.stale_min_s), offline
// (lost; retrying with exponential backoff and full jitter).
// Events: 'state', 'hello', 'telemetry' (detail: suitView()), 'attestation'.

(function (root, factory) {
    const api = factory();
    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    } else {
        Object.assign(root, api);
    }
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    // Used only until the first discovery document supplies the stream's own policy.
    const BOOTSTRAP_POLICY = Object.freeze({
        reconnect_initial_s: 0.5, reconnect_max_s: 8.0, stale_after_periods: 10, stale_min_s: 0.5,
    });
    const SCHEMA_VERSION = 1;
    const FACT_KEYS = Object.freeze([
        ['envelope_sha256', 'envelopeSha256'],
        ['model_sha256', 'modelSha256'],
        ['suit_spec_sha256', 'suitSpecSha256'],
    ]);

    // ---- vector maths on [x, y, z] and quaternions {w, x, y, z} (body to world) ----
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    // proto3 JSON leaves out an unset message and zero fields: both read as the default, 0
    const vec = (v) => [Number(v?.x ?? 0), Number(v?.y ?? 0), Number(v?.z ?? 0)];
    const degrees = (radians) => (radians * 180) / Math.PI;
    const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

    // [0, 360): a heading of -1e-20 (north, by rounding) is 0, never 359.99...
    function wrapDegrees(value) {
        const wrapped = ((value % 360) + 360) % 360;
        return wrapped >= 360 ? 0 : wrapped;
    }

    function rotate(q, v) {
        // v' = v + 2w(u x v) + 2u x (u x v), u = (x, y, z)
        const u = [q.x, q.y, q.z];
        const t = cross(u, v).map((c) => 2 * c);
        const ut = cross(u, t);
        return [v[0] + q.w * t[0] + ut[0], v[1] + q.w * t[1] + ut[1], v[2] + q.w * t[2] + ut[2]];
    }

    function attitude(q, frame) {
        const up = frame.up;
        const front = frame.front;
        const right = cross(front, up);
        const frontWorld = rotate(q, front);
        const upWorld = rotate(q, up);
        const rightWorld = rotate(q, right);
        const level = frontWorld.map((c, i) => c - dot(frontWorld, up) * up[i]);
        return {
            headingDeg: wrapDegrees(degrees(Math.atan2(dot(level, right), dot(level, front)))),
            pitchDeg: degrees(Math.asin(clamp(dot(frontWorld, up), -1, 1))),
            rollDeg: degrees(Math.atan2(-dot(rightWorld, up), dot(upWorld, up))),
        };
    }

    function bigint(value) {
        // proto3 JSON sends 64-bit counts as numbers while exact, as strings beyond.
        return BigInt(typeof value === 'number' ? Math.trunc(value) : String(value));
    }

    function limitNames(mask, enums) {
        const bits = bigint(mask);
        return Object.entries(enums.Limit || {})
            .filter(([, number]) => number > 0 && ((bits >> BigInt(number)) & 1n) === 1n)
            .map(([name]) => name);
    }

    // One Telemetry message as what a HUD shows, in the stream's own frame and units.
    function suitView(telemetry, doc) {
        const state = telemetry.state;
        const safety = telemetry.safety;
        const velocity = vec(state.velocityMps);
        return Object.assign(attitude(state.attitude, doc.frame), {
            frame: bigint(telemetry.frame),
            simTimeS: Number(state.simTimeS),
            positionM: vec(state.positionM),
            altitudeM: dot(vec(state.positionM), doc.frame.up),
            speedMps: Math.sqrt(dot(velocity, velocity)),
            climbMps: dot(velocity, doc.frame.up),
            onGround: Boolean(state.onGround),
            batterySoc: Number(state.batterySoc),
            maxTempC: Number(state.maxTempC),
            verdict: safety.verdict,
            mode: safety.mode,
            limits: limitNames(safety.limitsHitMask, doc.enums),
            braking: {
                toward: safety.brakingToward,
                marginM: Number(safety.brakingMarginM),
                stoppingAltitudeM: Number(safety.stoppingAltitudeM),
            },
            thrustN: Math.sqrt(dot(vec(safety.thrustN), vec(safety.thrustN))),
            clampedThrustN: Number(safety.clampedThrustDeltaN),
            intent: intentView(telemetry.intent, doc.frame),
        });
    }

    function intentView(intent, frame) {
        const target = intent.targetM ? vec(intent.targetM) : null;   // absent when the goal has no position
        return {
            kind: intent.kind,
            sequence: bigint(intent.sequence),
            targetM: target,
            targetAltitudeM: target ? dot(target, frame.up) : null,
        };
    }

    function checkDocument(doc) {
        if (!doc || doc.schema_version !== SCHEMA_VERSION) {
            throw new Error(`discovery document schema ${doc && doc.schema_version} is not ${SCHEMA_VERSION}`);
        }
        if (!doc.websocket || !doc.websocket.subprotocols || !doc.websocket.subprotocols.json) {
            throw new Error('the stream offers no WebSocket JSON endpoint');
        }
        return doc;
    }

    function factsDiffer(a, b) {
        return FACT_KEYS.some(([key]) => a[key] !== b[key]);
    }

    function helloFacts(hello) {
        return Object.fromEntries(FACT_KEYS.map(([key, field]) => [key, hello[field]]));
    }

    class SuitLink extends EventTarget {
        constructor(options) {
            super();
            this.discoveryUrl = options.discoveryUrl;
            this.clientName = options.clientName || 'hud';
            this.maxRateHz = options.maxRateHz || 0;          // 0: the server's cap for viewers
            this.WebSocket = options.WebSocket || root().WebSocket;
            this.fetch = options.fetch || root().fetch.bind(root());
            this.random = options.random || Math.random;
            this.timers = options.timers || { set: setTimeout.bind(null), clear: clearTimeout.bind(null) };
            this.pageHost = options.pageHost || (root().location && root().location.hostname) || '';
            this.policy = BOOTSTRAP_POLICY;
            this.state = 'searching';
            this.reason = '';
            this.doc = null;
            this.facts = null;
            this.hello = null;
            this.socket = null;
            this.closedReason = '';
            this.attempt = 0;
            this.retryTimer = null;
            this.staleTimer = null;
            this.running = false;
        }

        start() {
            if (!this.running) {
                this.running = true;
                this.cycle();
            }
            return this;
        }

        stop() {
            this.running = false;
            this.timers.clear(this.retryTimer);
            this.timers.clear(this.staleTimer);
            if (this.socket) {
                this.socket.close(1000, 'the HUD closed the link');
            }
            this.socket = null;
            this.setState('offline', 'stopped');
        }

        setState(state, reason) {
            if (state === this.state && reason === this.reason) {
                return;
            }
            this.state = state;
            this.reason = reason || '';
            this.dispatchEvent(new CustomEvent('state', { detail: { state, reason: this.reason } }));
        }

        async cycle() {
            if (!this.running) {
                return;
            }
            try {
                this.doc = checkDocument(await this.discover());
                this.policy = Object.assign({}, BOOTSTRAP_POLICY, this.doc.hud);
                this.connect();
            } catch (error) {
                this.retry(this.doc ? 'offline' : 'searching', error.message);
            }
        }

        async discover() {
            const response = await this.fetch(this.discoveryUrl, { cache: 'no-store' });
            if (!response.ok) {
                throw new Error(response.status === 404 ? 'the suit stream is not running' :
                    `discovery failed: HTTP ${response.status}`);
            }
            return response.json();
        }

        url() {
            const endpoint = this.doc.websocket;
            const wildcard = endpoint.host === '0.0.0.0' || endpoint.host === '::';
            if (!wildcard || !this.pageHost) {
                return endpoint.url;
            }
            const host = this.pageHost.includes(':') ? `[${this.pageHost}]` : this.pageHost;
            return `ws://${host}:${endpoint.port}${endpoint.path}`;
        }

        connect() {
            this.setState('connecting', this.url());
            const socket = new this.WebSocket(this.url(), [this.doc.websocket.subprotocols.json]);
            this.socket = socket;
            this.closedReason = '';
            socket.onopen = () => this.subscribe(socket);
            socket.onmessage = (event) => this.receive(socket, event.data);
            socket.onclose = (event) => this.lost(socket, event);
        }

        subscribe(socket) {
            const subscribe = { clientName: this.clientName, role: 'STREAM_ROLE_VIEWER', maxRateHz: this.maxRateHz };
            socket.send(JSON.stringify({ subscribe }));
        }

        receive(socket, data) {
            if (socket !== this.socket) {
                return;
            }
            let message;
            try {
                message = JSON.parse(data);
            } catch (error) {
                socket.close(1002, 'unreadable message');
                return;
            }
            if (message.hello) {
                this.welcome(socket, message.hello);
            } else if (message.telemetry) {
                this.telemetry(message.telemetry);
            } else if (message.closed) {
                this.closedReason = message.closed.reason;
            }
        }

        welcome(socket, hello) {
            if (hello.protocolVersion !== this.doc.protocol.version) {
                socket.close(1002, `protocol ${hello.protocolVersion} is not ${this.doc.protocol.version}`);
                return;
            }
            const facts = helloFacts(hello);
            if (factsDiffer(facts, this.doc.facts)) {   // the document was published by another run
                this.closedReason = 'the stream is not the one the discovery document describes';
                socket.close(1000, 'discovery mismatch');
                return;
            }
            if (this.facts && factsDiffer(facts, this.facts)) {
                this.dispatchEvent(new CustomEvent('attestation', { detail: { before: this.facts, after: facts } }));
            }
            this.facts = facts;
            this.hello = hello;
            this.attempt = 0;
            this.dispatchEvent(new CustomEvent('hello', { detail: hello }));
        }

        telemetry(message) {
            if (!this.hello || !this.doc) {
                return;
            }
            this.setState('live', '');
            this.watchStaleness();
            this.dispatchEvent(new CustomEvent('telemetry', { detail: suitView(message, this.doc) }));
        }

        watchStaleness() {
            this.timers.clear(this.staleTimer);
            const periods = Number(this.policy.stale_after_periods);
            const silentMs = 1000 * Math.max(Number(this.policy.stale_min_s), periods / Number(this.hello.rateHz));
            this.staleTimer = this.timers.set(() => this.setState('stale', 'telemetry stopped arriving'), silentMs);
        }

        lost(socket, event) {
            if (socket !== this.socket) {
                return;
            }
            this.socket = null;
            this.hello = null;
            this.timers.clear(this.staleTimer);
            this.retry('offline', this.closedReason || event.reason || `connection closed (${event.code})`);
        }

        // Exponential backoff with full jitter: a crowd of HUDs never retries in step.
        backoffMs() {
            const ceiling = Math.min(this.policy.reconnect_max_s, this.policy.reconnect_initial_s * 2 ** this.attempt);
            this.attempt += 1;
            return 1000 * Math.max(this.policy.reconnect_initial_s, this.random() * ceiling);
        }

        retry(state, reason) {
            if (!this.running) {
                return;
            }
            this.setState(state, reason);
            this.timers.clear(this.retryTimer);
            this.retryTimer = this.timers.set(() => this.cycle(), this.backoffMs());
        }
    }

    function root() {
        return typeof self !== 'undefined' ? self : globalThis;
    }

    return { SuitLink, suitView, limitNames, attitude, wrapDegrees };
});
