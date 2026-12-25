// The Worker's two doors. Cloudflare starts a Worker only when every export of this file is a handler, so everything else lives in core.js.
//   default  the public address: thumbnails by signed link, everything else with a token of TOKENS (the Mac pushes through here)
//   wiki     the llm-wiki Worker, through a service binding with entrypoint = "wiki". Not reachable from the internet, so it needs no token:
//            the wiki has already decided who may ask (CEN-76; Conner 2026-12-24: agents search Muser through the llm-wiki MCP)
import { caller, capture, findAncestors, listBoards, openBoard, push, recordFeedback, refuse, Refused, saveBoard, status, thumb } from './core.js';
import { mcp } from './mcp.js';

const body = request => request.json().catch(() => refuse(400, 'not JSON'));

async function answered(work) {
  try { return await work(); } catch (e) {
    if (e instanceof Refused) return Response.json({ error: e.message }, { status: e.status });
    console.error(e);
    return Response.json({ error: 'the hosted copy failed; the log says why' }, { status: 500 });
  }
}

export default {
  fetch: (request, env) => answered(async () => {
    const url = new URL(request.url), path = url.pathname;
    const pic = path.match(/^\/thumb\/(img_[0-9a-f]{32})$/)?.[1];
    if (pic && request.method === 'GET') return thumb(env, url, pic);
    const who = await caller(request, env);
    if (path.startsWith('/push/')) {
      if (who.role !== 'push') refuse(403, 'this token may search, not push');
      const r = await push(env, url, request, path.slice(6));
      return r instanceof Response ? r : Response.json(r);
    }
    const post = request.method === 'POST' ? await body(request) : null;
    if (path === '/mcp') return post ? await mcp(env, url.origin, { name: who.name, write: true }, post) : new Response(null, { status: 405 });
    if (path === '/api/ancestors' && post) return Response.json(await findAncestors(env, url.origin, post));
    if (path === '/api/feedback' && post) return Response.json(await recordFeedback(env, who.name, post));
    if (path === '/api/capture' && post) return Response.json(await capture(env, who.name, post));
    if (path === '/api/boards') return Response.json(post ? await saveBoard(env, who.name, post) : { boards: await listBoards(env, url.searchParams.get('context')) });
    if (path.startsWith('/api/boards/') && !post) return Response.json(await openBoard(env, path.slice(12)));
    if (path === '/api/status' && !post) return Response.json(await status(env));
    return refuse(404, 'no such thing');
  }),
};

/** One JSON-RPC message, with who asks in x-wiki-agent and whether they may write in x-wiki-write. The host of the URL is this Worker's public one: thumbnail links are made from it. */
export const wiki = {
  fetch: (request, env) => answered(async () => mcp(env, new URL(request.url).origin,
    { name: decodeURIComponent(request.headers.get('x-wiki-agent') || 'llm-wiki'), write: request.headers.get('x-wiki-write') === '1' }, await body(request))),
};
