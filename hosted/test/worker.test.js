import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { pick } from '../src/core.js';
import worker, * as doors from '../src/index.js';
import { d1, vectorize } from './fakes.js';

const sha = s => createHash('sha256').update(s).digest('hex');
const id = n => 'img_' + sha(`file ${n}`).slice(0, 32);
const TOKENS = JSON.stringify({ claude: { sha256: sha('reads'), role: 'read' }, mac: { sha256: sha('pushes'), role: 'push' } });
const vec = n => Buffer.from(new Float32Array([1, n / 100, 0]).buffer).toString('base64');       // image n is the nearer to image 0 the smaller n is

async function hosted(n = 0, more = () => ({})) {
  const env = { DB: d1(), VECTORS: vectorize(), TOKENS };
  const call = async (token, method, path, body) => {
    const r = await worker.fetch(new Request('https://m.example' + path, { method, headers: token ? { authorization: `Bearer ${token}` } : {}, body: body && (body instanceof Uint8Array ? body : JSON.stringify(body)) }), env);
    return { status: r.status, body: r.headers.get('content-type')?.includes('json') ? await r.json() : r };
  };
  const rows = Array.from({ length: n }, (_, i) => ({ image_id: id(i), digest: 'd', folder: 'ideas', day: '2026-12-01', vector: vec(i), ...more(i) }));
  for (let i = 0; i < n; i += 50) assert.equal((await call('pushes', 'POST', '/push/images', { model: 'm', rows: rows.slice(i, i + 50) })).status, 200);
  if (n) await call('pushes', 'POST', '/push/done', { index_version: 'v1', indexed_through: '2026-12-01' });
  const seek = body => call('reads', 'POST', '/api/ancestors', body);
  return { env, call, seek, ids: r => r.body.results.map(x => x.image_id) };
}

test('nobody gets in without a token, and a reader cannot push', async () => {
  const h = await hosted(3);
  for (const t of [null, 'wrong']) for (const [m, p] of [['GET', '/api/status'], ['POST', '/api/ancestors'], ['POST', '/mcp'], ['GET', '/push/state'], ['GET', '/nothing']])
    assert.equal((await h.call(t, m, p, m === 'POST' ? {} : undefined)).status, 401, `${m} ${p}`);
  assert.equal((await h.call('reads', 'POST', '/push/delete', { ids: [id(0)] })).status, 403);
  for (const broken of [undefined, '', 'not json', '{"a":null}']) { h.env.TOKENS = broken; assert.equal((await h.call('reads', 'GET', '/api/status')).status, 401); }
});

test('an image of the library gives its nine nearest, itself left out', async () => {
  const h = await hosted(30), r = await h.seek({ image_id: id(0) });
  assert.equal(r.body.status, 'ok');
  assert.deepEqual(h.ids(r), Array.from({ length: 9 }, (_, i) => id(i + 1)));
  assert.equal(r.body.left_out.seed, 1);
  // the very same file, sent as bytes, is the same seed
  const b = await h.seek({ image_b64: 'data:image/png;base64,' + Buffer.from('file 0').toString('base64'), k: 3 });
  assert.deepEqual(h.ids(b), [id(1), id(2), id(3)]);
});

test('what it cannot do it says', async () => {
  const h = await hosted(0);
  assert.equal((await h.seek({ image_id: id(0) })).body.status, 'not_yet_indexed');
  const g = await hosted(5, i => (i === 2 ? { whys: [{ text: 'The lantern light', at: '2026-12-01', provenance: 'conner' }] } : { caption: 'a boat' }));
  const fresh = await g.seek({ image_b64: Buffer.from('new picture').toString('base64') });
  assert.equal(fresh.body.status, 'not_yet_indexed'); assert.match(fresh.body.message, /only be taken in on the Mac/);
  const text = await g.seek({ text: 'lanterns "at" night* OR' });         // quotes and operators are only words here
  assert.equal(text.body.status, 'degraded_text'); assert.deepEqual(g.ids(text), [id(2)]); assert.equal(text.body.results[0].card.why, 'The lantern light');
  const none = await g.seek({ text: 'zeppelin' }); assert.equal(none.body.status, 'empty'); assert.ok(none.body.message);
  assert.equal((await g.seek({ image_id: id(99) })).status, 404);
  assert.equal((await g.seek({ image_id: id(1), text: 'x' })).status, 400);
  assert.equal((await g.seek({ image_id: id(1), k: 61 })).status, 400);
});

test('junk, nsfw and copies stay out; a pool that ran dry is told', async () => {
  const h = await hosted(8, i => ({ junk: i === 1 ? 70 : 10, nsfw: i === 2 ? 0.95 : 0.9, related: i === 3 ? [id(4)] : [] }));
  const r = await h.seek({ image_id: id(0) });
  assert.deepEqual(h.ids(r), [3, 5, 6, 7].map(id)); assert.deepEqual(r.body.left_out, { seed: 1, junk: 1, nsfw: 1, copy: 1 });
  assert.equal(r.body.pool_exhausted, undefined);
  assert.ok(h.ids(await h.seek({ image_id: id(0), allow_nsfw: true })).includes(id(2)));
  const big = await hosted(130, i => ({ junk: i < 95 ? 99 : 0 })), b = await big.seek({ image_id: id(0) });
  assert.equal(b.body.results.length, 5); assert.equal(b.body.pool_exhausted, true);
  assert.deepEqual(pick([], 9), { taken: [], left: {} });
});

test('feedback leaves out what a project rejected; used brings it back', async () => {
  const h = await hosted(12), say = (kind, n) => h.call('reads', 'POST', '/api/feedback', { context: 'tea', kind, image_ids: n.map(id) });
  await say('rejected', [1, 2]); await say('used', [2]); await say('seen', [1, 3]);
  const near = async x => h.ids(await h.seek({ image_id: id(0), k: 2, context: 'tea', ...x }));
  assert.deepEqual(await near(), [id(2), id(3)]);
  assert.deepEqual(await near({ exclude: 'seen' }), [id(4), id(5)]);
  assert.deepEqual(await near({ context: 'other' }), [id(1), id(2)]);
  assert.equal((await say('liked', [1])).status, 400); assert.equal((await say('used', [99])).status, 404);
  const board = (await h.call('reads', 'POST', '/api/boards', { context: 'tea', images: [{ image_id: id(5), why: 'the roof' }] })).body;
  assert.deepEqual((await h.call('reads', 'GET', '/api/boards/' + board.board_id)).body, board);
  const box = (await h.call('pushes', 'GET', '/push/outbox')).body;
  assert.equal(box.events.length, 6); assert.equal(box.events[0].actor, 'claude'); assert.equal(box.boards[0].board_id, board.board_id);
  assert.equal((await h.call('pushes', 'GET', `/push/outbox?event=${box.events.at(-1).seq}&board=1`)).body.events.length, 0);
});

test('a thumbnail link works without a token, for that image and until it ends', async () => {
  const h = await hosted(3); await h.call('pushes', 'PUT', '/push/thumb/' + id(1), new Uint8Array([1, 2, 3]));
  const url = new URL((await h.seek({ image_id: id(0) })).body.results[0].thumb_url), at = url.pathname + url.search;
  const r = await h.call(null, 'GET', at); assert.equal(r.status, 200); assert.deepEqual([...new Uint8Array(await r.body.arrayBuffer())], [1, 2, 3]);
  assert.equal((await h.call(null, 'GET', at.replace(id(1), id(2)))).status, 403);
  assert.equal((await h.call(null, 'GET', at.replace(/until=\d+/, 'until=99999999999999'))).status, 403);
  assert.equal((await h.call(null, 'GET', '/thumb/' + id(1))).status, 403);
});

test('pushing: a change replaces, a delete takes everything, another model is refused', async () => {
  const h = await hosted(4, () => ({ caption: 'boat' }));
  await h.call('pushes', 'POST', '/push/images', { model: 'm', rows: [{ image_id: id(1), digest: 'e', caption: 'lighthouse' }] });
  assert.equal(h.env.VECTORS.all.size, 4);
  assert.deepEqual(h.ids(await h.seek({ text: 'lighthouse' })), [id(1)]); assert.equal(h.ids(await h.seek({ text: 'boat' })).length, 3);
  assert.equal((await h.call('pushes', 'GET', '/push/state')).body.images[id(1)], 'e');
  await h.call('pushes', 'POST', '/push/delete', { ids: [id(1)] });
  assert.equal((await h.seek({ text: 'lighthouse' })).body.status, 'empty'); assert.ok(!h.env.VECTORS.all.has(id(1)));
  assert.equal((await h.call('pushes', 'POST', '/push/images', { model: 'other', rows: [] })).status, 409);
});

test('MCP: tools, pictures for the agent, seen in the context, errors as text', async () => {
  const h = await hosted(5); await h.call('pushes', 'PUT', '/push/thumb/' + id(1), new Uint8Array([7]));
  const rpc = async (method, params, i = 1) => (await h.call('reads', 'POST', '/mcp', { jsonrpc: '2.0', id: i, method, params })).body;
  assert.equal((await rpc('initialize', { protocolVersion: '2025-06-18' })).result.serverInfo.name, 'muser-hosted');
  assert.equal((await h.call('reads', 'POST', '/mcp', { jsonrpc: '2.0', method: 'notifications/initialized' })).status, 202);
  assert.deepEqual((await rpc('tools/list')).result.tools.map(t => t.name), ['find_ancestors', 'save_image', 'record_feedback', 'save_board', 'open_board', 'list_boards', 'index_info']);
  const r = (await rpc('tools/call', { name: 'find_ancestors', arguments: { image_id: id(0), context: 'tea', k: 2 } })).result;
  assert.equal(JSON.parse(r.content[0].text).results.length, 2);
  assert.deepEqual(r.content.slice(1), [{ type: 'text', text: `1. ${id(1)}` }, { type: 'image', data: 'Bw==', mimeType: 'image/webp' }]);
  assert.deepEqual(h.ids(await h.seek({ image_id: id(0), context: 'tea', exclude: 'seen' })), [id(3), id(4)]);
  const bad = (await rpc('tools/call', { name: 'find_ancestors', arguments: {} })).result; assert.equal(bad.isError, true); assert.match(bad.content[0].text, /exactly one seed/);
  assert.equal((await rpc('nothing')).error.code, -32601);
});

test('the Worker file exports only handlers: Cloudflare refuses to start it otherwise', () => {
  assert.deepEqual(Object.keys(doors).sort(), ['default', 'wiki']);
  for (const d of Object.values(doors)) assert.equal(typeof d.fetch, 'function');
});

test('the wiki asks for its agents without a token; a caller that may only read leaves no trace', async () => {
  const h = await hosted(12);
  const ask = async (write, method, params) => (await (await doors.wiki.fetch(new Request('https://m.example/mcp', { method: 'POST', headers: { 'x-wiki-agent': 'muse', 'x-wiki-write': write ? '1' : '0' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }) }), h.env)).json()).result;
  const names = async write => (await ask(write, 'tools/list')).tools.map(t => t.name);
  assert.deepEqual(await names(false), ['find_ancestors', 'open_board', 'list_boards', 'index_info']);
  assert.equal((await names(true)).length, 7);
  const events = () => h.env.DB.raw.prepare('SELECT actor, kind FROM events').all().map(e => ({ ...e }));
  const find = write => ask(write, 'tools/call', { name: 'find_ancestors', arguments: { image_id: id(0), k: 2, context: 'poster' } });
  const got = JSON.parse((await find(false)).content[0].text);
  assert.deepEqual(got.results.map(r => r.image_id), [id(1), id(2)]); assert.deepEqual(events(), []);
  assert.equal((await ask(false, 'tools/call', { name: 'record_feedback', arguments: { context: 'poster', kind: 'used', image_ids: [id(1)] } })).isError, true);
  assert.deepEqual(events(), []);
  await find(true); assert.deepEqual(events(), [{ actor: 'muse', kind: 'seen' }, { actor: 'muse', kind: 'seen' }]);
});

test('a rejected image takes its grouped copies with it, and copies of the seed are no ancestors', async () => {
  const pairs = { 0: 1, 1: 0, 2: 3, 3: 2 }, h = await hosted(7, i => ({ related: i in pairs ? [id(pairs[i])] : [] }));
  const plain = await h.seek({ image_id: id(0) });
  assert.deepEqual(h.ids(plain), [2, 4, 5, 6].map(id)); assert.deepEqual(plain.body.left_out, { seed: 1, copy: 2 });
  await h.call('reads', 'POST', '/api/feedback', { context: 'tea', kind: 'rejected', image_ids: [id(2)] });
  const r = await h.seek({ image_id: id(0), context: 'tea' });
  assert.deepEqual(h.ids(r), [4, 5, 6].map(id)); assert.equal(r.body.left_out.context, 2);
});

test('the card names the newest board the image is on', async () => {
  const h = await hosted(4), save = title => h.call('reads', 'POST', '/api/boards', { context: 'tea', title, images: [{ image_id: id(1) }] });
  await save('first'); h.env.DB.raw.exec("UPDATE boards SET created_at = '2020-01-01T00:00:00Z'"); await save('second');
  const [a, b] = (await h.seek({ image_id: id(0) })).body.results;
  assert.match(a.card.tie, /^on the board "second" \(\d{4}-\d\d-\d\d\)$/); assert.equal(b.card.tie, null);
});

test('an image or a why given here waits for the Mac, and only the Mac can fetch it', async () => {
  const h = await hosted(3), png = Buffer.concat([Buffer.from([0x89]), Buffer.from('PNG and more')]), pic = 'img_' + sha(png).slice(0, 32);
  const give = body => h.call('reads', 'POST', '/api/capture', body), waiting = async () => (await h.call('reads', 'GET', '/api/status')).body.captures_waiting;
  for (const bad of [{}, { image_id: id(1) }, { image_id: id(1), why: '  ' }, { image_id: id(1), image_b64: 'eA==', why: 'x' }, { image_b64: 'eA==' }, { image_b64: '%' }, { image_id: id(1), why: 'x'.repeat(501) }, { image_id: id(1), why: 5 }])
    assert.equal((await give(bad)).status, 400, JSON.stringify(bad));
  assert.equal((await give({ image_id: id(99), why: 'x' })).status, 404);
  const big = await give({ image_b64: Buffer.concat([png, Buffer.alloc(1_990_000)]).toString('base64') }); assert.equal(big.status, 413); assert.match(big.body.error, /save it on the Mac/);
  assert.equal(await waiting(), 0);

  const got = await give({ image_b64: 'data:image/png;base64,' + png.toString('base64'), why: 'the  roof\nline', why_by: 'conner' });
  assert.deepEqual([got.body.image_id, got.body.status], [pic, 'waiting']);
  assert.equal((await give({ image_b64: png.toString('base64') })).body.status, 'waiting'); assert.equal(await waiting(), 1);       // the same again adds nothing
  assert.match((await h.seek({ image_b64: png.toString('base64') })).body.message, /waits for the Mac/);
  assert.equal((await give({ image_id: id(1), why: 'low light' })).body.status, 'ok');
  assert.deepEqual((await h.seek({ image_id: id(0) })).body.results[0].why.map(w => [w.text, w.provenance]), [['low light', 'agent']]);

  for (const p of ['captures', 'capture/1']) assert.equal((await h.call('reads', 'GET', '/push/' + p)).status, 403);
  const box = (await h.call('pushes', 'GET', '/push/captures')).body.captures;
  assert.deepEqual(box.map(c => [c.seq, c.image_id, c.why, c.provenance, c.has_image]), [[1, pic, 'the roof line', 'conner', 1], [2, id(1), 'low light', 'agent', 0]]);
  assert.deepEqual(Buffer.from(await (await h.call('pushes', 'GET', '/push/capture/1')).body.arrayBuffer()), png);
  await h.call('pushes', 'POST', '/push/took', { seq: 2 });
  assert.equal(await waiting(), 0); assert.equal((await h.call('pushes', 'GET', '/push/capture/1')).status, 404);
  assert.deepEqual(h.env.DB.raw.prepare('SELECT seq, image FROM captures').all().map(r => ({ ...r })), [{ seq: 2, image: null }]);
  await h.call('pushes', 'POST', '/push/delete', { ids: [id(1)] });
  assert.equal(h.env.DB.raw.prepare('SELECT COUNT(*) AS n FROM captures').get().n, 0);
});

test('a phrase finds an image by its why or board note, first and marked', async () => {
  const say = (text, provenance = 'agent', at = '2026-12-01') => [{ text, at, provenance }];
  const h = await hosted(12, i => ({ 7: { whys: say('low timber ceilings') }, 8: { whys: say('Timber, the ceiling', 'conner', '2026-11-01') }, 9: { caption: 'a timber ceiling' }, 5: { whys: say('a timber boat') } }[i] ?? {}));
  const seek = async more => (await h.seek({ text: 'the timber ceiling', k: 6, ...more })).body.results;
  let r = await seek();                                                       // by words only
  assert.deepEqual(r.slice(0, 2).map(x => [x.image_id, x.found_by, x.found_why.text]), [[id(8), 'why', 'Timber, the ceiling'], [id(7), 'why', 'low timber ceilings']]);
  assert.ok(r.slice(2).every(x => !x.found_by) && r.some(x => x.image_id === id(9)) && new Set(r.map(x => x.image_id)).size === r.length);
  await h.call('pushes', 'POST', '/push/phrases', { model: 'm', phrases: [{ phrase: 'the timber ceiling', vector: vec(0) }] });
  r = await seek();                                                           // and by meaning
  assert.deepEqual(r.map(x => x.image_id), [8, 7, 0, 1, 2, 3].map(id)); assert.match(r[0].card.now, /^found by the words of its note/);
  assert.deepEqual((await seek({ k: 2 })).map(x => x.image_id), [id(8), id(0)]);       // at most half of the answer
  await h.call('reads', 'POST', '/api/capture', { image_id: id(10), why: 'ceiling of old timber', why_by: 'conner' });
  await h.call('reads', 'POST', '/api/boards', { context: 'hall', images: [{ image_id: id(11), why: 'timber on the ceiling' }] });
  assert.deepEqual((await seek({ k: 8 })).slice(0, 4).map(x => x.image_id), [10, 8, 11, 7].map(id));    // given here a moment ago
  await h.call('reads', 'POST', '/api/feedback', { context: 'hall', kind: 'rejected', image_ids: [id(10)] });
  assert.equal((await seek({ context: 'hall' }))[0].image_id, id(8));
});
