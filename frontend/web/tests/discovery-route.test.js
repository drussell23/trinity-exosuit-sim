// discovery-route.js with a fake response: node --test frontend/web/tests/discovery-route.test.js
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { discoveryHandler } = require('../discovery-route.js');

function response() {
    const res = { statusCode: 200, headers: {}, body: undefined, contentType: undefined };
    res.setHeader = (name, value) => { res.headers[name] = value; };
    res.status = (code) => { res.statusCode = code; return res; };
    res.json = (value) => { res.body = value; return res; };
    res.type = (type) => { res.contentType = type; return res; };
    res.send = (text) => { res.body = text; return res; };
    return res;
}

async function serve(file) {
    const res = response();
    await discoveryHandler(file)({}, res);
    return res;
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'discovery-'));

test('a published document is served as JSON and never cached', async () => {
    const file = path.join(dir, 'ok.json');
    fs.writeFileSync(file, '{"schema_version": 1}\n');
    const res = await serve(file);
    assert.equal(res.statusCode, 200);
    assert.equal(res.contentType, 'application/json');
    assert.deepEqual(JSON.parse(res.body), { schema_version: 1 });
    assert.equal(res.headers['Cache-Control'], 'no-store');
});

test('no document: 404, the stream is not running', async () => {
    const res = await serve(path.join(dir, 'missing.json'));
    assert.equal(res.statusCode, 404);
    assert.match(res.body.error, /not running/);
    assert.equal(res.headers['Cache-Control'], 'no-store');
});

test('a document that is not JSON is refused, not passed on', async () => {
    const file = path.join(dir, 'torn.json');
    fs.writeFileSync(file, '{"schema_ver');
    const res = await serve(file);
    assert.equal(res.statusCode, 500);
    assert.match(res.body.error, /not JSON/);
});

test('an unreadable path is a server error, not "not running"', async () => {
    const res = await serve(dir);   // a directory: EISDIR
    assert.equal(res.statusCode, 500);
});
