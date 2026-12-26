const express = require('express');
const compression = require('compression');
const cors = require('cors');
const path = require('path');
const { discoveryHandler } = require('./discovery-route');

const app = express();
const PORT = process.env.PORT || 8080;

// Enable compression for better performance
app.use(compression());

// Enable CORS for development
app.use(cors());

// Pages: the flight display at /, and the suit link it loads at /shared/.
const hudPath = path.join(__dirname, 'hud');
const sharedPath = path.join(__dirname, 'shared');

app.use('/', express.static(hudPath));
app.use('/shared', express.static(sharedPath));

// The running suit stream's discovery document, for js/suit-link.js. scripts/serve_suit.py
// publishes it at config/telemetry.yaml's websocket.discovery_file (repo-relative;
// EXOSUIT_DISCOVERY_FILE overrides it for this server).
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const DISCOVERY_FILE = path.resolve(REPO_ROOT, process.env.EXOSUIT_DISCOVERY_FILE || 'build/stream/endpoint.json');
app.get('/suit-stream/endpoint.json', discoveryHandler(DISCOVERY_FILE));

// Start server. PORT=0 picks a free port; EXOSUIT_HUD_NO_OPEN=1 leaves the browser alone (tests).
const server = app.listen(PORT, () => {
    const url = `http://localhost:${server.address().port}`;
    console.log(`Trinity Exosuit HUD on ${url}`);
    console.log(`  flight display  ${url}/`);
    console.log(`  suit stream     ${DISCOVERY_FILE} (written by scripts/serve_suit.py)`);
    if (process.env.EXOSUIT_HUD_NO_OPEN) {
        return;
    }
    const opener = { darwin: 'open', win32: 'start ""' }[process.platform];
    if (opener) {
        require('child_process').exec(`${opener} ${url}`);
    }
});
