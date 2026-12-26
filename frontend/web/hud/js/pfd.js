// pfd.js -- the primary flight display: attitude, heading, speed and altitude, drawn on one canvas.
//
// Everything it draws comes from a suit-link view and the stream's discovery document:
// the ceiling and floor are the envelope's, the amber bug is the limiter's stopping
// altitude (where braking as hard as it may would end), the violet bug the intent's
// target. Tape spans adapt so those stay in sight; tick steps are chosen from the span.
// With no data each instrument shows a failure flag (ATT, HDG, SPD, ALT), never a value.
// Colours are the page's CSS custom properties: the palette lives only in hud.css.

(function (root, factory) {
    const api = factory();
    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    } else {
        root.HudPfd = api;
    }
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    const STYLE = Object.freeze({
        pitchVisibleDeg: 40,        // the attitude window spans this much pitch, top to bottom
        headingVisibleDeg: 60,
        speedMinSpanMps: 20,
        altitudeMinSpanM: 30,
        spanMargin: 1.3,            // a tape shows this much more than it must
        spanFollow: 0.12,           // per frame, the share of the way a tape span moves to its new size
        tapeTicks: 8,               // about this many labelled ticks on a tape
        rollTicksDeg: [10, 20, 30, 45, 60],
        layout: { tape: 0.13, heading: 0.09, gap: 0.015 },
        font: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
    });
    const COLORS = ['sky', 'ground', 'sym', 'ref', 'mind', 'caution', 'warning', 'ok', 'dim', 'panel', 'line', 'text'];

    // ---- pure geometry (tested) ----
    function niceStep(span, count) {
        const raw = span / count;
        const magnitude = 10 ** Math.floor(Math.log10(raw));
        for (const multiple of [1, 2, 5, 10]) {
            if (raw <= multiple * magnitude + 1e-12) {
                return multiple * magnitude;
            }
        }
        return 10 * magnitude;
    }

    function ticks(center, span, step) {
        const out = [];
        for (let v = Math.ceil((center - span / 2) / step) * step; v <= center + span / 2 + 1e-9; v += step) {
            out.push(Number(v.toFixed(9)));
        }
        return out;
    }

    function follow(current, wanted, rate) {
        return current === null || !Number.isFinite(current) ? wanted : current + (wanted - current) * rate;
    }

    // How tall the altitude tape must be to keep the stopping point and the target in sight.
    function altitudeSpan(view, style) {
        const reach = [0];
        if (view.braking.toward && view.braking.toward !== 'BARRIER_UNSPECIFIED') {
            reach.push(Math.abs(view.braking.stoppingAltitudeM - view.altitudeM));
        }
        if (view.intent.targetAltitudeM !== null) {
            reach.push(Math.abs(view.intent.targetAltitudeM - view.altitudeM));
        }
        return Math.max(style.altitudeMinSpanM, 2 * style.spanMargin * Math.max(...reach.filter(Number.isFinite)));
    }

    function speedSpan(view, style) {
        return Math.max(style.speedMinSpanMps, 2 * style.spanMargin * view.speedMps);
    }

    function layout(width, height, style) {
        const gap = style.gap * width;
        const tape = style.tape * width;
        const top = style.heading * height + gap;
        return {
            heading: { x: tape + 2 * gap, y: gap, w: width - 2 * tape - 4 * gap, h: style.heading * height },
            speed: { x: gap, y: top, w: tape, h: height - top - gap },
            altitude: { x: width - tape - gap, y: top, w: tape, h: height - top - gap },
            attitude: { x: tape + 2 * gap, y: top, w: width - 2 * tape - 4 * gap, h: height - top - gap },
        };
    }

    // ---- drawing ----
    function text(ctx, value, x, y, size, color, align) {
        ctx.font = `${Math.round(size)}px ${STYLE.font}`;
        ctx.fillStyle = color;
        ctx.textAlign = align || 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(value, x, y);
    }

    function line(ctx, x1, y1, x2, y2, color, width) {
        ctx.strokeStyle = color;
        ctx.lineWidth = width || 1;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
    }

    function flag(ctx, area, label, c) {
        const size = Math.max(12, area.h * 0.06);
        ctx.strokeStyle = c.caution;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(area.x + area.w / 2 - size * 1.4, area.y + area.h / 2 - size * 0.8, size * 2.8, size * 1.6);
        text(ctx, label, area.x + area.w / 2, area.y + area.h / 2, size, c.caution);
    }

    function horizonAndLadder(ctx, area, view, c) {
        const scale = area.h / STYLE.pitchVisibleDeg;
        const big = 4 * Math.hypot(area.w, area.h);
        ctx.rotate((-view.rollDeg * Math.PI) / 180);
        ctx.translate(0, view.pitchDeg * scale);
        ctx.fillStyle = c.sky;
        ctx.fillRect(-big, -big, 2 * big, big);
        ctx.fillStyle = c.ground;
        ctx.fillRect(-big, 0, 2 * big, big);
        line(ctx, -big, 0, big, 0, c.text, 1.5);
        for (let p = -90; p <= 90; p += 5) {
            if (p === 0 || Math.abs(p - view.pitchDeg) > STYLE.pitchVisibleDeg / 2 - 2.5) {   // whole rungs only
                continue;
            }
            const half = area.w * (p % 10 === 0 ? 0.12 : 0.06);
            line(ctx, -half, -p * scale, half, -p * scale, c.text, 1);
            if (p % 10 === 0) {
                text(ctx, String(Math.abs(p)), -half - 18, -p * scale, area.h * 0.032, c.text);
                text(ctx, String(Math.abs(p)), half + 18, -p * scale, area.h * 0.032, c.text);
            }
        }
    }

    function rollScale(ctx, area, view, c) {
        const radius = Math.min(area.w, area.h) * 0.4;
        ctx.strokeStyle = c.text;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(0, 0, radius, (-150 * Math.PI) / 180, (-30 * Math.PI) / 180);
        ctx.stroke();
        for (const t of [0, ...STYLE.rollTicksDeg, ...STYLE.rollTicksDeg.map((v) => -v)]) {
            const a = ((t - 90) * Math.PI) / 180;
            const inner = radius * (t % 30 === 0 ? 0.92 : 0.95);
            line(ctx, inner * Math.cos(a), inner * Math.sin(a), radius * Math.cos(a), radius * Math.sin(a), c.text, 1);
        }
        ctx.rotate((-view.rollDeg * Math.PI) / 180);
        ctx.fillStyle = c.ref;
        ctx.beginPath();
        ctx.moveTo(0, -radius + 2);
        ctx.lineTo(-8, -radius + 16);
        ctx.lineTo(8, -radius + 16);
        ctx.closePath();
        ctx.fill();
    }

    function suitSymbol(ctx, area, c) {
        const wing = area.w * 0.14;
        ctx.strokeStyle = c.ref;
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(-wing, 0);
        ctx.lineTo(-wing * 0.35, 0);
        ctx.lineTo(-wing * 0.2, wing * 0.18);
        ctx.moveTo(wing, 0);
        ctx.lineTo(wing * 0.35, 0);
        ctx.lineTo(wing * 0.2, wing * 0.18);
        ctx.stroke();
        ctx.fillStyle = c.ref;
        ctx.fillRect(-3, -3, 6, 6);
    }

    function attitude(ctx, area, view, c) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(area.x, area.y, area.w, area.h);
        ctx.clip();
        ctx.translate(area.x + area.w / 2, area.y + area.h / 2);
        ctx.save();
        horizonAndLadder(ctx, area, view, c);
        ctx.restore();
        ctx.save();
        rollScale(ctx, area, view, c);
        ctx.restore();
        suitSymbol(ctx, area, c);
        ctx.restore();
    }

    function headingTape(ctx, area, view, c) {
        const scale = area.w / STYLE.headingVisibleDeg;
        const middle = area.x + area.w / 2;
        ctx.fillStyle = c.panel;
        ctx.fillRect(area.x, area.y, area.w, area.h);
        for (const t of ticks(view.headingDeg, STYLE.headingVisibleDeg, 5)) {
            const x = middle + (t - view.headingDeg) * scale;
            const major = t % 10 === 0;
            line(ctx, x, area.y + area.h, x, area.y + area.h * (major ? 0.55 : 0.75), c.dim, 1);
            if (t % 30 === 0) {
                const name = { 0: 'N', 90: 'E', 180: 'S', 270: 'W' }[((t % 360) + 360) % 360];
                text(ctx, name || String(((t % 360) + 360) % 360 / 10), x, area.y + area.h * 0.32, area.h * 0.34, c.text);
            }
        }
        readout(ctx, { x: middle, y: area.y + area.h * 0.32, w: area.h * 1.6, h: area.h * 0.6 },
            String(Math.round(view.headingDeg) % 360).padStart(3, '0'), c);
    }

    function readout(ctx, box, value, c, color) {
        ctx.fillStyle = c.panel;
        ctx.strokeStyle = color || c.sym;
        ctx.lineWidth = 1.5;
        ctx.fillRect(box.x - box.w / 2, box.y - box.h / 2, box.w, box.h);
        ctx.strokeRect(box.x - box.w / 2, box.y - box.h / 2, box.w, box.h);
        text(ctx, value, box.x, box.y, box.h * 0.62, color || c.sym);
    }

    function band(ctx, area, y1, y2, color) {
        const top = Math.max(area.y, Math.min(y1, y2));
        const bottom = Math.min(area.y + area.h, Math.max(y1, y2));
        if (bottom > top) {
            ctx.fillStyle = color;
            ctx.globalAlpha = 0.28;
            ctx.fillRect(area.x, top, area.w, bottom - top);
            ctx.globalAlpha = 1;
        }
    }

    function bug(ctx, area, y, color, inner) {
        if (y < area.y || y > area.y + area.h) {
            return;
        }
        const x = inner ? area.x : area.x + area.w;
        const d = inner ? 10 : -10;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + d, y - 7);
        ctx.lineTo(x + d, y + 7);
        ctx.closePath();
        ctx.fill();
    }

    // One vertical tape (speed or altitude): a header row (unit), the moving scale, a footer row.
    function tape(ctx, area, spec, c) {
        const row = area.w * 0.22;
        const body = { x: area.x, y: area.y + row, w: area.w, h: area.h - 2 * row, readout: area.w * 0.3 };
        const center = area.x + area.w / 2;
        ctx.fillStyle = c.panel;
        ctx.fillRect(area.x, area.y, area.w, area.h);
        text(ctx, spec.unit, center, area.y + row / 2, area.w * 0.12, c.dim);
        if (spec.foot) {
            text(ctx, spec.foot, center, area.y + area.h - row / 2, area.w * 0.12, c.sym);
        }
        ctx.save();
        ctx.beginPath();
        ctx.rect(body.x, body.y, body.w, body.h);
        ctx.clip();
        scale(ctx, body, spec, c);
        ctx.restore();
        readout(ctx, { x: center, y: body.y + body.h / 2, w: area.w * 0.86, h: body.readout }, spec.label, c);
    }

    // The moving part of a tape: envelope bands, ticks with labels, bugs.
    function scale(ctx, body, spec, c) {
        const perUnit = body.h / spec.span;
        const at = (v) => body.y + body.h / 2 - (v - spec.value) * perUnit;
        (spec.bands || []).forEach((b) => band(ctx, body, at(b.from), at(b.to), b.color));
        const step = niceStep(spec.span, STYLE.tapeTicks);
        const edge = spec.inner ? body.x : body.x + body.w;
        for (const t of ticks(spec.value, spec.span, step / 2)) {
            const major = Math.abs(t / step - Math.round(t / step)) < 1e-6;
            line(ctx, edge, at(t), edge + (spec.inner ? 1 : -1) * body.w * (major ? 0.22 : 0.12), at(t), c.dim, 1);
            if (major && t >= (spec.floor ?? -Infinity) && labelClear(at(t), body, body.readout)) {
                text(ctx, String(Number(t.toFixed(3))), body.x + body.w / 2, at(t), body.w * 0.15, c.text);
            }
        }
        (spec.bugs || []).forEach((b) => bug(ctx, body, at(b.value), b.color, spec.inner));
    }

    // A tape label is drawn only clear of the value box and of the tape's ends.
    function labelClear(y, body, box) {
        const half = body.w * 0.1;
        return y - half > body.y && y + half < body.y + body.h && Math.abs(y - (body.y + body.h / 2)) > box / 2 + half;
    }

    // Vertical speed: an arrow only when the suit is climbing or sinking at the shown precision.
    function verticalSpeed(climbMps) {
        const shown = Math.abs(climbMps).toFixed(1);
        if (Number(shown) === 0) {
            return `${shown} m/s`;
        }
        return `${climbMps > 0 ? '▲' : '▼'} ${shown} m/s`;
    }

    function altitudeSpec(view, doc, span, c) {
        const envelope = doc.envelope || {};
        const bugs = [];
        if (view.braking.toward && view.braking.toward !== 'BARRIER_UNSPECIFIED') {
            bugs.push({ value: view.braking.stoppingAltitudeM, color: view.braking.marginM < 0 ? c.warning : c.caution });
        }
        if (view.intent.targetAltitudeM !== null) {
            bugs.push({ value: view.intent.targetAltitudeM, color: c.mind });
        }
        const bands = [];
        if (Number.isFinite(envelope.max_altitude_m)) {
            bands.push({ from: envelope.max_altitude_m, to: envelope.max_altitude_m + span, color: c.warning });
        }
        if (Number.isFinite(envelope.min_altitude_m)) {
            bands.push({ from: envelope.min_altitude_m, to: envelope.min_altitude_m - span, color: c.warning });
        }
        return { value: view.altitudeM, span, bands, bugs, inner: true, unit: 'ALT m',
            label: view.altitudeM.toFixed(1) };
    }

    function colors(element) {
        const style = typeof getComputedStyle === 'function' ? getComputedStyle(element) : null;
        return Object.fromEntries(COLORS.map((name) => [name,
            (style && style.getPropertyValue(`--${name}`).trim()) || '#888']));
    }

    // The display: setDoc() once per hello, draw(view or null) every animation frame.
    function createPfd(canvas) {
        const state = { doc: null, altitudeSpan: null, speedSpan: null, colors: colors(canvas) };
        return {
            setDoc(doc) {
                state.doc = doc;
                state.colors = colors(canvas);
            },
            draw(view) {
                const ctx = fit(canvas);
                const box = layout(canvas.width, canvas.height, STYLE.layout);
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                if (!view || !state.doc) {
                    noData(ctx, box, state.colors);
                    return;
                }
                state.altitudeSpan = follow(state.altitudeSpan, altitudeSpan(view, STYLE), STYLE.spanFollow);
                state.speedSpan = follow(state.speedSpan, speedSpan(view, STYLE), STYLE.spanFollow);
                instruments(ctx, box, view, state);
            },
        };
    }

    function instruments(ctx, box, view, state) {
        const c = state.colors;
        attitude(ctx, box.attitude, view, c);
        headingTape(ctx, box.heading, view, c);
        tape(ctx, box.speed, { value: view.speedMps, span: state.speedSpan, floor: 0, unit: 'SPD m/s',
            label: view.speedMps.toFixed(1) }, c);
        tape(ctx, box.altitude, Object.assign(altitudeSpec(view, state.doc, state.altitudeSpan, c),
            { foot: verticalSpeed(view.climbMps) }), c);
    }

    function noData(ctx, box, c) {
        for (const [name, label] of [['attitude', 'ATT'], ['heading', 'HDG'], ['speed', 'SPD'], ['altitude', 'ALT']]) {
            ctx.fillStyle = c.panel;
            ctx.fillRect(box[name].x, box[name].y, box[name].w, box[name].h);
            flag(ctx, box[name], label, c);
        }
    }

    function fit(canvas) {
        const ratio = (typeof devicePixelRatio === 'number' && devicePixelRatio) || 1;
        const width = Math.round(canvas.clientWidth * ratio);
        const height = Math.round(canvas.clientHeight * ratio);
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }
        return canvas.getContext('2d');
    }

    return { STYLE, createPfd, niceStep, ticks, follow, altitudeSpan, speedSpan, layout, verticalSpeed };
});
