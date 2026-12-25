// The same search over MCP (Streamable HTTP, no session): agents reach it through the llm-wiki MCP (index.js `wiki`),
// which puts muser_ before each name; without it the names are those of the Mac's own server. `reads`: also for a caller that may not write.
import { capture, findAncestors, listBoards, openBoard, recordFeedback, Refused, saveBoard, status } from './core.js';

const str = description => ({ type: 'string', description }), CONTEXT = str('The project or session this is for, e.g. "tea house poster"');
const TOOLS = [
  { name: 'find_ancestors', reads: true, description: "Find what in the user's own image library an image descends from: about nine of their own images, with why each was saved. This is the hosted copy, for when the Mac is off: "
      + 'the seed is an image of the library (image_id, or the bytes of the very same file). A phrase asked here before is searched by meaning (ok); a new one is matched by words in notes and captions (degraded_text) and searched by meaning after the next sync of the Mac. An image whose saved why or board note has all the words comes first, marked found_by "why". Always read `status` and `message`.',
    inputSchema: { type: 'object', properties: { image_id: str('Id of an image in the library (img_...)'), image_b64: str('The file itself, base64; must be a file already in the library'), text: str('A phrase; a new one is matched by words only until the next sync'),
      k: { type: 'integer', minimum: 1, maximum: 60, default: 9 }, context: CONTEXT, exclude: { type: 'string', enum: ['rejected', 'seen', 'none'], default: 'rejected' }, allow_nsfw: { type: 'boolean', default: false } } },
    run: async (env, origin, who, a) => {
      const r = await findAncestors(env, origin, a);
      // with a context, what is handed over counts as seen there, as on the Mac
      if (who.write && a.context?.trim() && r.results.length) await recordFeedback(env, who.name, { context: a.context, kind: 'seen', image_ids: r.results.map(x => x.image_id) });
      return r;
    }, pictures: r => r.results.map(x => x.image_id) },
  { name: 'save_image', description: "Keep an image for the user's library with one line on why, or add a why to an image that is here (image_id). A new image waits for the Mac and can be found after its next syncs; `status` says which. At most 1.9 MB.",
    inputSchema: { type: 'object', properties: { image_b64: str('A new image, base64: JPEG, PNG, WebP or GIF'), image_id: str('An image already here (img_...)'), why: str('One line on what it is kept for'),
      why_by: { type: 'string', enum: ['conner', 'agent'], default: 'agent', description: "conner only for Conner's own words, verbatim" } } },
    run: (env, _, who, a) => capture(env, who.name, a) },
  { name: 'record_feedback', description: 'Remember that images were used or rejected in a project; later searches with that context leave out the rejected ones.',
    inputSchema: { type: 'object', required: ['context', 'kind', 'image_ids'], properties: { context: CONTEXT, kind: { type: 'string', enum: ['seen', 'used', 'rejected'] }, image_ids: { type: 'array', items: { type: 'string' } }, note: str('Why') } },
    run: (env, _, who, a) => recordFeedback(env, who.name, a) },
  { name: 'save_board', description: 'Save a final selection as a board that never changes and can be cited by its id.',
    inputSchema: { type: 'object', required: ['context', 'images'], properties: { context: CONTEXT, title: str('Title'), query: str('What was asked for'),
      images: { type: 'array', items: { type: 'object', required: ['image_id'], properties: { image_id: str('img_...'), why: str('Why it is on the board') } } } } },
    run: (env, _, who, a) => saveBoard(env, who.name, a) },
  { name: 'open_board', reads: true, description: 'Open a saved board exactly as it was saved.', inputSchema: { type: 'object', required: ['board_id'], properties: { board_id: str('board_...') } },
    run: (env, _, who, a) => openBoard(env, a.board_id), pictures: r => r.image_ids },
  { name: 'list_boards', reads: true, description: "Saved boards, newest first; give a context for one project's only.", inputSchema: { type: 'object', properties: { context: CONTEXT } }, run: async (env, _, who, a) => ({ boards: await listBoards(env, a.context) }) },
  { name: 'index_info', reads: true, description: 'How many images the hosted copy holds, and up to when.', inputSchema: { type: 'object', properties: {} }, run: env => status(env) },
];

/** The thumbnails themselves, so that the agent sees them; numbered as in the list. At most 12, to keep the answer small. */
async function pictures(env, ids) {
  const some = ids.slice(0, 12), out = [];
  if (!some.length) return out;
  const rows = new Map((await env.DB.prepare(`SELECT image_id, webp FROM thumbs WHERE image_id IN (${some.map(() => '?').join(',')})`).bind(...some).all()).results.map(r => [r.image_id, new Uint8Array(r.webp)]));
  some.forEach((id, i) => {
    const w = rows.get(id);
    if (!w) return;
    let s = '';
    for (let o = 0; o < w.length; o += 0x8000) s += String.fromCharCode(...w.subarray(o, o + 0x8000));
    out.push({ type: 'text', text: `${i + 1}. ${id}` }, { type: 'image', data: btoa(s), mimeType: 'image/webp' });
  });
  return out;
}

async function answer(env, origin, who, { method, params }) {
  if (method === 'initialize') return { protocolVersion: params?.protocolVersion ?? '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'muser-hosted', version: '0.1.0' } };
  if (method === 'ping') return {};
  if (method === 'tools/list') return { tools: TOOLS.filter(t => who.write || t.reads).map(({ name, description, inputSchema, reads }) => ({ name, description, inputSchema, annotations: { readOnlyHint: !!reads } })) };
  if (method !== 'tools/call') return null;
  const tool = TOOLS.find(t => t.name === params?.name);
  if (!tool) return { isError: true, content: [{ type: 'text', text: `no tool ${params?.name}` }] };
  if (!who.write && !tool.reads) return { isError: true, content: [{ type: 'text', text: `${tool.name} writes, and this connection may only read` }] };
  try {
    const r = await tool.run(env, origin, who, params.arguments ?? {});
    return { content: [{ type: 'text', text: JSON.stringify(r) }, ...await pictures(env, tool.pictures?.(r) ?? [])] };
  } catch (e) {
    if (!(e instanceof Refused)) throw e;
    return { isError: true, content: [{ type: 'text', text: e.message }] };
  }
}

export async function mcp(env, origin, who, msg) {
  if (Array.isArray(msg) || msg?.jsonrpc !== '2.0') return Response.json({ jsonrpc: '2.0', id: null, error: { code: -32600, message: 'one JSON-RPC message' } }, { status: 400 });
  if (msg.id === undefined) return new Response(null, { status: 202 });
  const result = await answer(env, origin, who, msg);
  return Response.json(result ? { jsonrpc: '2.0', id: msg.id, result } : { jsonrpc: '2.0', id: msg.id, error: { code: -32601, message: `no method ${msg.method}` } });
}
