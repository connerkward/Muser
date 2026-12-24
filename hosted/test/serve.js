// The Worker on a local port with the stand-ins, for tests/test_hosted.py. Prints its port. Env: TOKENS.
import { createServer } from 'node:http';
import worker from '../src/index.js';
import { d1, vectorize } from './fakes.js';

const env = { DB: d1(), VECTORS: vectorize(), TOKENS: process.env.TOKENS };
const server = createServer(async (req, res) => {
  const parts = []; for await (const c of req) parts.push(c);
  const body = parts.length ? Buffer.concat(parts) : undefined;
  const r = await worker.fetch(new Request(`http://127.0.0.1${req.url}`, { method: req.method, headers: req.headers, body }), env);
  res.writeHead(r.status, Object.fromEntries(r.headers)); res.end(Buffer.from(await r.arrayBuffer()));
}).listen(0, '127.0.0.1', () => console.log(server.address().port));
