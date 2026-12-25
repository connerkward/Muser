// Muser when the Mac is off (CEN-76): a private, read-mostly copy of the library that answers seed -> ancestors.
//
// The Mac makes everything (vectors, records, thumbnails) and pushes it here (`muser sync-hosted`, muser/hosted.py). This copy can be deleted and
// pushed again at any time; the only things born here are feedback events, boards and captures, which the Mac fetches back at its next sync.
// Nothing here can turn a new picture or a phrase into a vector. Such a seed gets a status that says so, never a silent empty list. A phrase is
// kept, the Mac makes its vector at the next sync, and from then on it is searched by meaning here too (CEN-72).

export const COUNT = 9, MOST = 60, POOL = 100, JUNK_MAX = 70, NSFW = 0.9;   // POOL: the most neighbours Vectorize gives at once
const KINDS = ['seen', 'used', 'rejected'], EXCLUDE = ['rejected', 'seen', 'none'];
const IMAGE_ID = /^img_[0-9a-f]{32}$/, DAY_MS = 86_400_000;

const WHY_MOST = 500, IMAGE_MOST = 1_990_000;   // a one-line why, as in muser/ingest.py; D1 holds at most 2,000,000 bytes in a row, the rest is for the why

export class Refused extends Error { constructor(status, message) { super(message); this.status = status; } }
export const refuse = (status, message) => { throw new Refused(status, message); };
const hex = buf => [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, '0')).join('');
const sha256 = async data => hex(await crypto.subtle.digest('SHA-256', typeof data === 'string' ? new TextEncoder().encode(data) : data));
const bytes = b64 => { try { return Uint8Array.from(atob(b64), c => c.charCodeAt(0)); } catch { return refuse(400, 'not base64'); } };
const now = () => new Date().toISOString().slice(0, 19) + 'Z';
const uid = () => crypto.randomUUID().replaceAll('-', '');
const marks = n => Array(n).fill('?').join(',');
const chunks = (list, n) => Array.from({ length: Math.ceil(list.length / n) }, (_, i) => list.slice(i * n, i * n + n));
const list = (v, name) => Array.isArray(v) ? v : refuse(400, `${name} must be a list`);

/** Rows of `sql` (with one `IN (??)`) for any number of ids: D1 takes at most 100 bound values in a statement. */
async function rowsFor(env, sql, ids) {
  const parts = chunks([...new Set(ids)], 90);
  if (!parts.length) return [];
  const got = await env.DB.batch(parts.map(p => env.DB.prepare(sql.replace('??', marks(p.length))).bind(...p)));
  return got.flatMap(r => r.results);
}

// ---- who is asking ---------------------------------------------------------------------------------------------------------------------------
// TOKENS = {"claude": {"sha256": "<hash of the token>", "role": "read"}, "lappy-heavy": {..., "role": "push"}}. Missing or broken: nobody gets in.
export async function caller(request, env) {
  const token = (request.headers.get('authorization') || '').match(/^Bearer (.+)$/)?.[1];
  let known = {};
  try { known = JSON.parse(env.TOKENS || '{}'); } catch { /* nobody */ }
  const h = token && await sha256(token);
  const who = h && Object.entries(known).find(([, t]) => t?.sha256 === h);
  if (!who) refuse(401, 'a valid token is needed');
  return { name: who[0], role: who[1].role };
}

/** Thumbnail links work without a token (an <img> cannot send one) but only for a day. A change of TOKENS ends them all. */
async function sign(env, id, until) {
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(env.TOKENS), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return hex(await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(`${id}.${until}`))).slice(0, 40);
}

export async function thumb(env, url, id) {
  const until = Number(url.searchParams.get('until')), sig = url.searchParams.get('sig') || '';
  if (!env.TOKENS || !(until > Date.now()) || sig !== await sign(env, id, until)) refuse(403, 'this link has ended; search again');
  const row = await env.DB.prepare('SELECT webp FROM thumbs WHERE image_id = ?').bind(id).first();
  if (!row) refuse(404, 'no thumbnail');
  return new Response(new Uint8Array(row.webp), { headers: { 'content-type': 'image/webp', 'cache-control': 'private, max-age=86400' } });
}

// ---- the search ------------------------------------------------------------------------------------------------------------------------------
const meta = async env => Object.fromEntries((await env.DB.prepare('SELECT key, value FROM meta').all()).results.map(r => [r.key, r.value]));

/** What a project already turned down (or saw): the last of used/rejected counts, as in muser/feedback.py. */
async function excluded(env, context, what) {
  if (!EXCLUDE.includes(what)) refuse(400, `exclude must be one of ${EXCLUDE.join(', ')}`);
  if (!context || what === 'none') return new Set();
  if (what === 'seen') return new Set((await env.DB.prepare('SELECT DISTINCT image_id FROM events WHERE context_id = ?').bind(context).all()).results.map(r => r.image_id));
  const rows = (await env.DB.prepare("SELECT image_id, kind FROM events WHERE context_id = ? AND kind != 'seen' ORDER BY at, seq").bind(context).all()).results;
  const last = new Map(rows.map(r => [r.image_id, r.kind]));
  return new Set([...last].filter(([, k]) => k === 'rejected').map(([i]) => i));
}

/** Similarity, then only taking things away. A turned-down image takes its grouped copies with it, as `Feedback.drop` does. No ranking of its own (muser/ancestors.py `pick`). `rows` stay in the search's order. */
export function pick(rows, k, { seedId, skip = new Set(), allowNsfw = false, maxJunk = JUNK_MAX, minAesthetic = null } = {}) {
  const taken = [], left = {}, gone = new Set();
  for (const r of rows) {
    if (taken.length === k) break;
    const copies = JSON.parse(r.related ?? '[]');
    const why = r.image_id === seedId ? 'seed'
      : skip.has(r.image_id) || copies.some(c => skip.has(c)) ? 'context'
      : !allowNsfw && r.nsfw > NSFW ? 'nsfw'
      : r.junk != null && r.junk >= maxJunk ? 'junk'
      : minAesthetic != null && r.aesthetic != null && r.aesthetic < minAesthetic ? 'below min_aesthetic'
      : gone.has(r.image_id) ? 'copy' : null;
    if (why === 'seed') for (const c of copies) gone.add(c);
    if (why) { left[why] = (left[why] || 0) + 1; continue; }
    taken.push(r); for (const c of copies) gone.add(c);
  }
  return { taken, left };
}

const WORD = /[\p{L}\p{N}]{3,}/gu;
/** The Mac's search embeds a phrase in lower case; this is the same phrase, and the key it is kept under. */
const phraseOf = text => text.trim().toLowerCase();
const words = text => [...new Set((text || '').toLowerCase().match(WORD) || [])];

const SMALL = new Set('the and for with that this from are was not but his her its our your have has all any out into very more some just like'.split(' '));
const NOTE_POOL = 500;
/** Images whose why or board note has every word of the phrase, as `find_whys` in muser/card.py: at the start of a word, Conner's own words first, then the newest. */
async function byWhy(env, text) {
  const asked = words(text).filter(w => !SMALL.has(w)).map(w => w.length > 3 && w.endsWith('s') ? w.slice(0, -1) : w);
  if (!asked.length) return new Map();
  const best = new Map(), better = (a, b) => (b.provenance === 'conner') - (a.provenance === 'conner') || (a.at < b.at ? 1 : a.at > b.at ? -1 : 0);
  const look = (id, note) => {
    const has = note.text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
    if (asked.every(w => has.some(h => h.startsWith(w))) && !(best.has(id) && better(best.get(id), note) <= 0)) best.set(id, note);
  };
  const [pushed, given, boards] = (await env.DB.batch([
    env.DB.prepare("SELECT i.image_id, i.whys FROM words JOIN images i ON i.n = words.rowid WHERE words MATCH ? AND i.whys != '[]' ORDER BY i.day DESC LIMIT ?").bind(asked.map(w => `"${w}"*`).join(' AND '), NOTE_POOL),
    env.DB.prepare('SELECT c.image_id, c.why AS text, c.at, c.provenance FROM captures c JOIN images i ON i.image_id = c.image_id WHERE c.why IS NOT NULL'),     // given here
    env.DB.prepare("SELECT body FROM boards WHERE origin = 'hosted' ORDER BY seq DESC LIMIT ?").bind(NOTE_POOL),
  ])).map(r => r.results);
  for (const r of pushed) for (const w of JSON.parse(r.whys)) look(r.image_id, { text: w.text, at: w.at ?? '', provenance: w.provenance });
  for (const { image_id, ...w } of given) look(image_id, w);
  for (const b of boards.map(r => JSON.parse(r.body))) for (const [i, t] of Object.entries(b.why_notes ?? {})) look(i, { text: t, at: b.created_at, provenance: b.actor === 'conner' ? 'conner' : 'agent' });
  return new Map([...best].sort((a, b) => better(a[1], b[1]) || (a[0] < b[0] ? 1 : -1)));
}

const floats = data => [...new Float32Array(data.buffer)];

async function neighbours(env, vector) {
  const near = (await env.VECTORS.query(vector, { topK: POOL })).matches;
  return { order: near.map(n => n.id), score: new Map(near.map(n => [n.id, n.score])) };
}

export async function findAncestors(env, origin, req) {
  const given = ['text', 'image_id', 'image_b64'].filter(n => typeof req[n] === 'string' && req[n].trim());
  if (given.length !== 1) refuse(400, 'give exactly one seed: text, image_id or image_b64');
  const kind = given[0], k = req.k ?? COUNT;
  if (!Number.isInteger(k) || k < 1 || k > MOST) refuse(400, `k must be 1 to ${MOST}`);
  const m = await meta(env);
  const answer = { status: 'ok', hosted: true, seed: { kind }, model: m.model ?? null, index_version: m.index_version ?? null, indexed_through: m.indexed_through ?? null, results: [], left_out: {} };
  if (!m.index_version) return { ...answer, status: 'not_yet_indexed', message: 'nothing has been pushed here yet; run `muser sync-hosted` on the Mac' };
  const skip = await excluded(env, req.context?.trim(), req.exclude ?? 'rejected');

  let order, score = new Map(), seedId = null, seedRow = null, asked = [], words_only = false, noted = new Map(), reach;
  if (kind === 'text') {
    // his notes and the captions, by word. Not the search by meaning: that needs the encoder on the Mac.
    answer.seed.text = req.text; asked = words(req.text);
    const phrase = phraseOf(req.text), kept = await env.DB.prepare('SELECT vector FROM phrases WHERE phrase = ?').bind(phrase).first();
    if (kept?.vector) ({ order, score } = await neighbours(env, floats(new Uint8Array(kept.vector)))); else {
    if (!kept) await env.DB.prepare('INSERT OR IGNORE INTO phrases (phrase, asked_at) VALUES (?, ?)').bind(phrase, now()).run();
    words_only = true;
    answer.message = 'the Mac is not asked here, so this phrase is matched by its words in notes and captions, not by meaning. It is kept: after the next sync of the Mac it is searched by meaning. An image from the library as the seed gets the full search now.';
    order = asked.length ? (await env.DB.prepare('SELECT i.image_id FROM words JOIN images i ON i.n = words.rowid WHERE words MATCH ? ORDER BY bm25(words), i.image_id LIMIT ?')
      .bind(asked.map(w => `"${w}"`).join(' OR '), POOL).all()).results.map(r => r.image_id) : [];
    }
  } else {
    seedId = kind === 'image_id' ? req.image_id.trim() : 'img_' + (await sha256(bytes(req.image_b64.split(',').pop()))).slice(0, 32);
    answer.seed.image_id = seedId;
    const [v] = IMAGE_ID.test(seedId) ? await env.VECTORS.getByIds([seedId]) : [];
    if (!v) {
      if (kind === 'image_id') refuse(404, `no image here has the id ${seedId}`);
      return { ...answer, status: 'not_yet_indexed', message: await waits(env, seedId) ? 'this picture is kept here and waits for the Mac; it can be a seed after the next sync.'
        : 'this picture is not in the hosted copy, and a new picture can only be taken in on the Mac. Give it to save_image: it can be a seed here after the next sync.' };
    }
    ({ order, score } = await neighbours(env, v.values));
  }
  reach = order.length;
  if (kind === 'text') {                 // in front, but at most half of the answer: the search itself is never pushed out
    noted = await byWhy(env, req.text);
    const front = [...noted.keys()].filter(i => !skip.has(i)).slice(0, Math.ceil(k / 2));
    noted = new Map(front.map(i => [i, noted.get(i)]));
    order = [...front, ...order.filter(i => !noted.has(i))];
  }
  const rows = new Map((await rowsFor(env, 'SELECT * FROM images WHERE image_id IN (??)', [...order, ...(seedId ? [seedId] : [])])).map(r => [r.image_id, r]));
  seedRow = rows.get(seedId);
  // a vector whose row is gone is a delete still under way: leave it out
  const { taken, left } = pick(order.map(i => rows.get(i)).filter(Boolean), k,
    { seedId, skip, allowNsfw: req.allow_nsfw === true, maxJunk: req.max_junk ?? JUNK_MAX, minAesthetic: req.min_aesthetic ?? null });

  const ids = taken.map(r => r.image_id), has = new Set((await rowsFor(env, 'SELECT image_id FROM thumbs WHERE image_id IN (??)', ids)).map(r => r.image_id));
  const use = new Map((await rowsFor(env, "SELECT image_id, MAX(at) AS last, MAX(CASE WHEN kind = 'used' THEN context_id END) AS used_in FROM events WHERE image_id IN (??) GROUP BY image_id", ids)).map(r => [r.image_id, r]));
  const on = new Map((await rowsFor(env, "SELECT e.image_id, b.body FROM events e JOIN boards b ON b.board_id = e.note WHERE e.kind = 'used' AND e.image_id IN (??) ORDER BY b.created_at", ids)).map(r => [r.image_id, JSON.parse(r.body)]));   // the newest board
  const said = await rowsFor(env, 'SELECT image_id, why AS text, at, provenance FROM captures WHERE why IS NOT NULL AND image_id IN (??) ORDER BY seq', ids);
  const until = Date.now() + DAY_MS;
  for (const r of taken) {
    const whys = JSON.parse(r.whys), b = on.get(r.image_id);
    for (const { image_id, ...w } of said) if (image_id === r.image_id && !whys.some(x => x.text === w.text)) whys.push(w);     // given here, not yet back from the Mac
    const first = whys.find(w => w.provenance === 'conner') ?? whys[0], u = use.get(r.image_id), s = score.get(r.image_id);
    const match = asked.filter(w => words(whys.map(x => x.text).join(' ')).includes(w)), same = !!r.cluster && r.cluster === seedRow?.cluster;
    answer.results.push({
      image_id: r.image_id, ...(noted.has(r.image_id) ? { found_by: 'why', found_why: noted.get(r.image_id) } : {}), score: s ?? null, folder: r.folder, file_date: r.day, width: r.width, height: r.height, junk: r.junk, aesthetic: r.aesthetic,
      caption: r.caption ? { text: r.caption, provenance: 'derived' } : null, why: whys,
      thumb_url: has.has(r.image_id) ? `${origin}/thumb/${r.image_id}?until=${until}&sig=${await sign(env, r.image_id, until)}` : null,
      original_url: r.drive_file_id ? `https://drive.google.com/open?id=${encodeURIComponent(r.drive_file_id)}` : null,
      card: {
        why: first?.text ?? null, why_by: first?.provenance ?? null, why_at: first?.at?.slice(0, 10) ?? null,
        inferred: first ? null : `inference: no why was saved. File dated ${r.day}, in ${r.folder}`, from: r.folder, date: r.day,
        source: r.source_url ? { source_url: r.source_url, platform: r.platform } : null,
        now: [noted.has(r.image_id) ? 'found by the words of its note' : s != null && `close to the seed (${s.toFixed(2)})`, match.length && `the note says ${match.map(w => `"${w}"`).join(', ')}`,
          same && `same group as the seed (${r.cluster})`, u ? `last shown ${u.last.slice(0, 10)}` : 'not shown before'].filter(Boolean).join('; '),
        tie: b ? `on the board "${b.title || b.context_id}" (${b.created_at.slice(0, 10)})` : u?.used_in ? `used in ${u.used_in}` : r.cluster ? `in the group ${r.cluster}` : null,
      },
    });
  }
  answer.left_out = left;
  // fewer than asked while the neighbour list was full: there may be more further out that this copy cannot reach
  if (taken.length < k && reach === POOL) answer.pool_exhausted = true;
  answer.status = !taken.length ? 'empty' : words_only ? 'degraded_text' : 'ok';
  if (answer.status === 'empty' && words_only) answer.degraded = 'text';
  return answer;
}

// ---- what is written here: feedback and boards -----------------------------------------------------------------------------------------------
const contextOf = c => (typeof c === 'string' && c.trim()) || refuse(400, 'a context (project or session name) is required');

async function known(env, ids) {
  for (const i of ids) if (!IMAGE_ID.test(i)) refuse(400, `not an image id: ${i}`);
  const have = new Set((await rowsFor(env, 'SELECT image_id FROM images WHERE image_id IN (??)', ids)).map(r => r.image_id));
  const lost = ids.filter(i => !have.has(i));
  if (lost.length) refuse(404, `no image here has the id ${lost[0]}`);
}

const addEvent = (env, e, origin) => env.DB.prepare('INSERT OR IGNORE INTO events (event_id, image_id, kind, context_id, at, actor, note, origin) VALUES (?, ?, ?, ?, ?, ?, ?, ?)')
  .bind(e.event_id, e.image_id, e.kind, e.context_id, e.at, e.actor ?? null, e.note ?? null, origin);
const addBoard = (env, b, origin) => env.DB.prepare('INSERT OR IGNORE INTO boards (board_id, context_id, created_at, body, origin) VALUES (?, ?, ?, ?, ?)')
  .bind(b.board_id, b.context_id, b.created_at, JSON.stringify(b), origin);

export async function recordFeedback(env, actor, { context, kind, image_ids, note }) {
  const context_id = contextOf(context), ids = [...new Set(list(image_ids, 'image_ids'))];
  if (!KINDS.includes(kind)) refuse(400, `kind must be one of ${KINDS.join(', ')}`);
  await known(env, ids);
  const at = now();
  if (ids.length) await env.DB.batch(ids.map(image_id => addEvent(env, { event_id: 'ev_' + uid(), image_id, kind, context_id, at, actor, note }, 'hosted')));
  return { recorded: ids.length, kind, context: context_id };
}

export async function saveBoard(env, actor, { context, images, title, query, seed }) {
  const context_id = contextOf(context), its = list(images, 'images'), ids = its.map(i => i?.image_id);
  if (!ids.length) refuse(400, 'a board needs at least one image');
  if (new Set(ids).size !== ids.length) refuse(400, 'the same image is on the board twice');
  await known(env, ids);
  const m = await meta(env);
  const board = { schema_version: 1, board_id: 'board_' + uid().slice(0, 12), context_id, title: title ?? null, seed: seed ?? null, query: query ?? null, model: m.model ?? null,
    index_version: m.index_version ?? null, image_ids: ids, why_notes: Object.fromEntries(its.filter(i => i.why).map(i => [i.image_id, String(i.why)])), files: {}, created_at: now(), actor };
  await env.DB.batch([addBoard(env, board, 'hosted'), ...ids.map(image_id => addEvent(env, { event_id: 'ev_' + uid(), image_id, kind: 'used', context_id, at: board.created_at, actor, note: board.board_id }, 'hosted'))]);
  return board;
}

const waits = async (env, id) => !!await env.DB.prepare('SELECT 1 AS yes FROM captures WHERE image_id = ? AND image IS NOT NULL').bind(id).first();
const TOOK = "COALESCE((SELECT CAST(value AS INTEGER) FROM meta WHERE key = 'took'), 0)";
const isImage = b => { const s = String.fromCharCode(...b.subarray(0, 12)); return s.startsWith('\xff\xd8\xff') || s.startsWith('\x89PNG') || s.startsWith('GIF8') || s.startsWith('RIFF') && s.endsWith('WEBP'); };

/** Keep a new image, or one line on why an image is kept, until the Mac fetches it (CEN-75). Only the Mac can make it searchable. */
export async function capture(env, actor, { image_id, image_b64, why, why_by }) {
  if (!!image_id === !!image_b64) refuse(400, 'give exactly one of image_id or image_b64');
  if (why != null && typeof why !== 'string') refuse(400, 'why must be a line of text');
  const text = why?.trim().replace(/\s+/g, ' ') || null;
  if (text?.length > WHY_MOST) refuse(400, `a why is one line of at most ${WHY_MOST} characters`);
  let id = image_id, data = null;
  if (image_id) { await known(env, [image_id]); if (!text) refuse(400, 'this image is already here; say why it is kept'); } else {
    if (typeof image_b64 !== 'string') refuse(400, 'image_b64 must be text');
    data = bytes(image_b64.split(',').pop());
    if (!isImage(data)) refuse(400, 'image_b64 is not a JPEG, PNG, WebP or GIF image');
    if (data.length > IMAGE_MOST) refuse(413, `at most ${IMAGE_MOST} bytes fit here and this image has ${data.length}; send a smaller one, or save it on the Mac`);
    id = 'img_' + (await sha256(data)).slice(0, 32);
    const have = await env.DB.prepare('SELECT 1 AS yes FROM images WHERE image_id = ?').bind(id).first();
    if (have || await waits(env, id)) data = null;
    if (!data && !text) return { image_id: id, status: have ? 'ok' : 'waiting', message: 'this image is already here' };
  }
  await env.DB.prepare('INSERT INTO captures (image_id, why, provenance, at, actor, image) VALUES (?, ?, ?, ?, ?, ?)').bind(id, text, why_by === 'conner' ? 'conner' : 'agent', now(), actor, data && data.buffer).run();
  const here = !!await env.DB.prepare('SELECT 1 AS yes FROM images WHERE image_id = ?').bind(id).first();
  return here ? { image_id: id, status: 'ok', message: 'the why shows here from now on, and the Mac keeps it at its next sync' }
    : { image_id: id, status: 'waiting', message: 'kept here; the Mac takes it in at its next sync, and it can be found here after the one that follows' };
}

export async function listBoards(env, context) {
  const q = context ? env.DB.prepare('SELECT body FROM boards WHERE context_id = ? ORDER BY created_at DESC, board_id DESC LIMIT 200').bind(context) : env.DB.prepare('SELECT body FROM boards ORDER BY created_at DESC, board_id DESC LIMIT 200');
  return (await q.all()).results.map(r => { const b = JSON.parse(r.body); return { board_id: b.board_id, context_id: b.context_id, title: b.title, images: b.image_ids.length, created_at: b.created_at }; });
}

export async function openBoard(env, id) {
  const row = await env.DB.prepare('SELECT body FROM boards WHERE board_id = ?').bind(id ?? '').first();
  return row ? JSON.parse(row.body) : refuse(404, `no board ${id}`);
}

export async function status(env) {
  const m = await meta(env), n = await env.DB.prepare('SELECT (SELECT COUNT(*) FROM images) AS images, (SELECT COUNT(*) FROM boards) AS boards').first();
  return { hosted: true, status: m.index_version ? 'ok' : 'not_yet_indexed', ...n, model: m.model ?? null, index_version: m.index_version ?? null, indexed_through: m.indexed_through ?? null, pushed_at: m.pushed_at ?? null,
    captures_waiting: (await env.DB.prepare(`SELECT COUNT(*) AS n FROM captures WHERE seq > ${TOOK}`).first()).n,
    phrases_waiting: (await env.DB.prepare('SELECT COUNT(*) AS n FROM phrases WHERE vector IS NULL').first()).n,
    text_search: 'by meaning for a phrase asked before the last sync; any other phrase by its words in notes and captions' };
}

// ---- the producer's side ---------------------------------------------------------------------------------------------------------------------
const COLUMNS = ['image_id', 'digest', 'folder', 'day', 'caption', 'whys', 'cluster', 'related', 'junk', 'nsfw', 'aesthetic', 'width', 'height', 'drive_file_id', 'source_url', 'platform'];

export async function push(env, url, request, what) {
  const get = request.method === 'GET';
  if (what === 'state' && get) {         // what is here, so that only what changed is sent
    const rows = (await env.DB.prepare('SELECT image_id, digest FROM images WHERE image_id > ? ORDER BY image_id LIMIT 5000').bind(url.searchParams.get('after') || '').all()).results;
    return { images: Object.fromEntries(rows.map(r => [r.image_id, r.digest])), next: rows.length === 5000 ? rows.at(-1).image_id : null, copy: (await meta(env)).copy ?? null };
  }
  if (what === 'outbox' && get) {        // born here, for the Mac to keep
    const after = n => Number(url.searchParams.get(n)) || 0;
    const ev = (await env.DB.prepare("SELECT * FROM events WHERE origin = 'hosted' AND seq > ? ORDER BY seq LIMIT 1000").bind(after('event')).all()).results;
    const bo = (await env.DB.prepare("SELECT seq, body FROM boards WHERE origin = 'hosted' AND seq > ? ORDER BY seq LIMIT 100").bind(after('board')).all()).results;
    return { events: ev, boards: bo.map(b => ({ seq: b.seq, ...JSON.parse(b.body) })) };
  }
  if (what === 'captures' && get)        // what waits for the Mac; the images themselves one by one, below
    return { captures: (await env.DB.prepare(`SELECT seq, image_id, why, provenance, at, actor, image IS NOT NULL AS has_image FROM captures WHERE seq > ${TOOK} ORDER BY seq LIMIT 100`).all()).results };
  const captured = what.match(/^capture\/(\d+)$/)?.[1];
  if (captured && get) {
    const row = await env.DB.prepare('SELECT image FROM captures WHERE seq = ? AND image IS NOT NULL').bind(Number(captured)).first();
    return row ? new Response(new Uint8Array(row.image), { headers: { 'content-type': 'application/octet-stream' } }) : refuse(404, 'no image waits under that number');
  }
  if (what === 'phrases' && get)         // asked here and still without a vector, for the Mac to make
    return { phrases: (await env.DB.prepare('SELECT phrase FROM phrases WHERE vector IS NULL ORDER BY asked_at LIMIT 1000').all()).results.map(r => r.phrase) };
  const thumbOf = what.match(/^thumb\/(img_[0-9a-f]{32})$/)?.[1];
  if (thumbOf && request.method === 'PUT') {
    const data = await request.arrayBuffer();
    if (!data.byteLength || data.byteLength > 200_000) refuse(413, 'a thumbnail is 1 to 200000 bytes');
    await env.DB.prepare('INSERT OR REPLACE INTO thumbs (image_id, webp) VALUES (?, ?)').bind(thumbOf, data).run();
    return { ok: true };
  }
  if (request.method !== 'POST') refuse(404, 'no such thing');
  const b = await request.json().catch(() => refuse(400, 'not JSON'));
  if (what === 'images') {               // the vector goes first: a row is only here when its vector is
    const rows = list(b.rows, 'rows'), model = (await meta(env)).model;
    if (!b.model || model && model !== b.model) refuse(409, `this copy holds vectors of ${model}; vectors of another model need a new, empty one (README, "Another model")`);
    // `copy` names this filling: after a rebuild the list of what was born here starts at 1 again, and the Mac must not go on at its old place
    if (!model) await env.DB.batch([env.DB.prepare("INSERT OR IGNORE INTO meta VALUES ('copy', ?)").bind(uid()), env.DB.prepare("INSERT OR IGNORE INTO meta VALUES ('model', ?)").bind(b.model)]);
    for (const r of rows) if (!IMAGE_ID.test(r.image_id) || !r.digest) refuse(400, 'a row needs image_id and digest');
    const vec = rows.filter(r => r.vector).map(r => ({ id: r.image_id, values: floats(bytes(r.vector)) }));
    if (vec.length) await env.VECTORS.upsert(vec);
    await env.DB.batch(rows.flatMap(r => [
      env.DB.prepare(`INSERT INTO images (${COLUMNS}) VALUES (${marks(COLUMNS.length)}) ON CONFLICT (image_id) DO UPDATE SET ${COLUMNS.slice(1).map(c => `${c} = excluded.${c}`)}`).bind(...COLUMNS.map(c => c === 'whys' || c === 'related' ? JSON.stringify(r[c] ?? []) : r[c] ?? null)),
      env.DB.prepare('DELETE FROM words WHERE rowid = (SELECT n FROM images WHERE image_id = ?)').bind(r.image_id),
      env.DB.prepare('INSERT INTO words (rowid, text) SELECT n, ? FROM images WHERE image_id = ?').bind([...(r.whys ?? []).map(w => w.text), r.caption].filter(Boolean).join('\n'), r.image_id),
    ]));
    return { rows: rows.length, vectors: vec.length };
  }
  if (what === 'phrases') {
    const its = list(b.phrases, 'phrases'), model = (await meta(env)).model;
    if (!b.model || model !== b.model) refuse(409, `this copy holds vectors of ${model}`);
    for (const p of its) if (typeof p.phrase !== 'string' || !p.vector) refuse(400, 'a phrase needs its text and its vector');
    if (its.length) await env.DB.batch(its.map(p => env.DB.prepare('INSERT INTO phrases (phrase, asked_at, vector) VALUES (?, ?, ?) ON CONFLICT (phrase) DO UPDATE SET vector = excluded.vector').bind(p.phrase, now(), bytes(p.vector).buffer)));
    return { phrases: its.length };
  }
  if (what === 'took') {                 // the Mac has everything up to here. A why stays only while its image is here; the next push brings it back with the record
    if (!Number.isInteger(b.seq) || b.seq < 1) refuse(400, 'seq must be a number');
    await env.DB.batch([env.DB.prepare("INSERT OR REPLACE INTO meta VALUES ('took', ?)").bind(String(b.seq)),
      env.DB.prepare('DELETE FROM captures WHERE seq <= ? AND image_id NOT IN (SELECT image_id FROM images)').bind(b.seq),
      env.DB.prepare('UPDATE captures SET image = NULL WHERE seq <= ? AND image IS NOT NULL').bind(b.seq)]);
    return { ok: true };
  }
  if (what === 'feedback') {
    const all = [...list(b.events, 'events').map(e => addEvent(env, e, 'local')), ...list(b.boards, 'boards').map(x => addBoard(env, x, 'local'))];
    if (all.length) await env.DB.batch(all);
    return { ok: true };
  }
  if (what === 'delete') {               // the rows first: from then on no search shows it, even if the rest fails
    const ids = list(b.ids, 'ids');
    if (ids.length) await env.DB.batch(chunks(ids, 90).flatMap(p => ['words WHERE rowid IN (SELECT n FROM images WHERE image_id IN (??))', 'images WHERE image_id IN (??)', 'thumbs WHERE image_id IN (??)', `captures WHERE seq <= ${TOOK} AND image_id IN (??)`]
      .map(q => env.DB.prepare('DELETE FROM ' + q.replace('??', marks(p.length))).bind(...p))));
    if (ids.length) await env.VECTORS.deleteByIds(ids);
    return { deleted: ids.length };
  }
  if (what === 'done') {
    await env.DB.batch([['index_version', b.index_version], ['indexed_through', b.indexed_through], ['pushed_at', now()]].filter(([, v]) => v).map(([key, v]) => env.DB.prepare('INSERT OR REPLACE INTO meta VALUES (?, ?)').bind(key, String(v))));
    return status(env);
  }
  return refuse(404, 'no such thing');
}
