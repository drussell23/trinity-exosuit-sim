// Drive js/suit-link.js against a real stream (backend/stream/tests/test_hud_link.py runs it):
//   node link-driver.js <discovery file> <telemetry frames to read>
// Prints one JSON line per event (state, hello, telemetry) and exits 0 once the frames are read.
'use strict';

const fs = require('node:fs/promises');
const { SuitLink } = require('../shared/suit-link.js');

const [file, wanted] = process.argv.slice(2);
const fetch = async () => {
    try {
        const text = await fs.readFile(file, 'utf8');
        return { ok: true, status: 200, json: async () => JSON.parse(text) };
    } catch (error) {
        return { ok: false, status: 404 };
    }
};
const print = (kind, detail) => console.log(JSON.stringify({ kind, detail },
    (key, value) => (typeof value === 'bigint' ? value.toString() : value)));

const link = new SuitLink({ discoveryUrl: file, fetch, clientName: 'e2e', maxRateHz: 50 });
let seen = 0;
link.addEventListener('state', (e) => print('state', e.detail));
link.addEventListener('hello', (e) => print('hello', e.detail));
link.addEventListener('telemetry', (e) => {
    print('telemetry', e.detail);
    seen += 1;
    if (seen >= Number(wanted)) {
        link.stop();
        process.exit(0);
    }
});
link.start();
