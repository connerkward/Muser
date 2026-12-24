// Stand-ins for Cloudflare's D1 (on Node's own SQLite, with D1's limit of 100 bound values) and Vectorize (exact cosine, at most 100 answers).
import { DatabaseSync } from 'node:sqlite';
import { readFileSync } from 'node:fs';

export function d1() {
  const db = new DatabaseSync(':memory:');
  db.exec(readFileSync(new URL('../schema.sql', import.meta.url), 'utf8'));
  const prepare = (sql, args = []) => {
    const rows = () => { const s = db.prepare(sql); return /^\s*SELECT/i.test(sql) ? s.all(...args) : (s.run(...args), []); };
    return {
      bind(...a) {
        if (a.length > 100) throw new Error('D1: too many SQL variables');
        if (a.some(v => v === undefined)) throw new Error('D1: undefined is not a value');
        return prepare(sql, a.map(v => v instanceof ArrayBuffer ? new Uint8Array(v) : v));
      },
      all: async () => ({ results: rows() }), first: async () => rows()[0] ?? null, run: async () => ({ results: rows() }), rows,
    };
  };
  return { prepare, raw: db, async batch(list) {
    db.exec('BEGIN');
    try { const out = list.map(s => ({ results: s.rows() })); db.exec('COMMIT'); return out; } catch (e) { db.exec('ROLLBACK'); throw e; }
  } };
}

export function vectorize() {
  const all = new Map(), cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] ** 2; y += b[i] ** 2; } return d / Math.sqrt(x * y); };
  return {
    all,
    async upsert(vs) { for (const v of vs) all.set(v.id, v.values); },
    async getByIds(ids) { return ids.filter(i => all.has(i)).map(id => ({ id, values: all.get(id) })); },
    async deleteByIds(ids) { for (const i of ids) all.delete(i); },
    async query(v, { topK }) {
      if (topK > 100) throw new Error('Vectorize: topK is at most 100');
      return { matches: [...all].map(([id, w]) => ({ id, score: cos(v, w) })).sort((a, b) => b.score - a.score).slice(0, topK) };
    },
  };
}
