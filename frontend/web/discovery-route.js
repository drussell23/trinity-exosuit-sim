// discovery-route.js -- serves the running suit stream's discovery document (backend/stream/discovery.py).
//
// scripts/serve_suit.py publishes the file and withdraws it on shutdown, so a
// missing file means "no stream running" (404). It is read on every request,
// since the port can change between runs, and is replaced atomically, so it is
// never served half-written; anything that is not JSON is refused (500), not passed on.
'use strict';

const fs = require('fs');

function discoveryHandler(file) {
    return async (req, res) => {
        res.setHeader('Cache-Control', 'no-store');
        let text;
        try {
            text = await fs.promises.readFile(file, 'utf8');
        } catch (error) {
            const missing = error.code === 'ENOENT';
            return res.status(missing ? 404 : 500).json({ error: missing ? 'the suit stream is not running' : error.message });
        }
        try {
            return res.type('application/json').send(JSON.stringify(JSON.parse(text)));
        } catch (error) {
            return res.status(500).json({ error: `discovery file is not JSON: ${error.message}` });
        }
    };
}

module.exports = { discoveryHandler };
