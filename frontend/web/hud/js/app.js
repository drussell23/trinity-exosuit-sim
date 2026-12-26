// app.js -- wires the link to the display: telemetry is kept as it arrives and drawn once per
// animation frame, so the display never runs faster than the screen or slower than the stream.

(function () {
    'use strict';

    const root = document.querySelector('[data-hud]');
    const discovery = document.querySelector('meta[name="suit-discovery"]').content;
    const pfd = HudPfd.createPfd(document.getElementById('pfd'));
    const panels = HudPanels.createPanels(root, document);
    const link = new SuitLink({ discoveryUrl: discovery, clientName: 'trinity-hud' });
    let latest = null;
    let stream = null;

    link.addEventListener('state', (event) => {
        if (event.detail.state !== 'live' && event.detail.state !== 'stale') {
            latest = null;   // no stale picture: an instrument without data shows its flag
        }
        root.dataset.link = event.detail.state;
        panels.setLink(event.detail.state, event.detail.reason, latest && latest.simTimeS);
    });
    link.addEventListener('hello', (event) => {
        stream = link.doc;
        pfd.setDoc(stream);
        panels.setStream(stream, event.detail);
    });
    link.addEventListener('attestation', () => {
        panels.log('The suit changed: new envelope, model or spec', 'warning', latest && latest.simTimeS);
    });
    link.addEventListener('telemetry', (event) => {
        latest = event.detail;
        panels.update(latest);
    });

    function frame() {
        pfd.draw(stream ? latest : null);
        requestAnimationFrame(frame);
    }

    panels.setLink(link.state, link.reason, null);
    link.start();
    requestAnimationFrame(frame);
})();
