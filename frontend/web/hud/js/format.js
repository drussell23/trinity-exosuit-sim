// format.js -- how the HUD writes numbers and names. A value that is missing or not finite is
// shown as a dash, never as a made-up zero.

(function (root, factory) {
    const api = factory();
    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    } else {
        root.HudFormat = api;
    }
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    const DASH = '—';

    function known(value) {
        return value !== null && value !== undefined && Number.isFinite(Number(value));
    }

    // A value that rounds to zero is 0.0, never -0.0
    function fixed(value, digits) {
        if (!known(value)) {
            return DASH;
        }
        const text = Number(value).toFixed(digits);
        return Number(text) === 0 ? text.replace('-', '') : text;
    }

    function signed(value, digits) {
        if (!known(value)) {
            return DASH;
        }
        const text = Math.abs(value).toFixed(digits);
        return Number(text) === 0 ? text : `${value < 0 ? '−' : '+'}${text}`;
    }

    // 000-359; 359.6 rounds to 000, not 360
    function heading(degrees) {
        if (!known(degrees)) {
            return DASH;
        }
        return String(Math.round(Number(degrees)) % 360).padStart(3, '0');
    }

    function percent(fraction) {
        return known(fraction) ? `${Math.round(100 * fraction)}%` : DASH;
    }

    function clock(seconds) {
        if (!known(seconds)) {
            return DASH;
        }
        const total = Math.max(0, Number(seconds));
        const minutes = Math.floor(total / 60);
        return `T+${String(minutes).padStart(2, '0')}:${(total - 60 * minutes).toFixed(1).padStart(4, '0')}`;
    }

    // The prefix protobuf style puts on an enum's values: IntentKind -> INTENT_KIND_
    function enumPrefix(type) {
        return `${String(type).replace(/([a-z0-9])([A-Z])/g, '$1_$2').toUpperCase()}_`;
    }

    // (INTENT_KIND_WAYPOINT, IntentKind) -> WAYPOINT; without a type, the first word is dropped
    function enumLabel(name, type) {
        if (!name) {
            return DASH;
        }
        const prefix = type ? enumPrefix(type) : /^[A-Z0-9]+_/.exec(name)?.[0] || '';
        const bare = String(name).startsWith(prefix) ? String(name).slice(prefix.length) : String(name);
        return bare.replace(/_/g, ' ');
    }

    function shortHash(hash) {
        return hash ? `${String(hash).slice(0, 8)}…` : DASH;
    }

    function vector(values, digits) {
        return values ? values.map((v) => fixed(v, digits)).join(' ') : DASH;
    }

    return { DASH, known, fixed, signed, heading, percent, clock, enumLabel, enumPrefix, shortHash, vector };
});
