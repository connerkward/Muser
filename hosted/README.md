# Muser when the Mac is off (CEN-76)

A private Cloudflare Worker with a copy of the library's vectors, notes and small thumbnails. Give it an image of the library and it answers with about nine
ancestors, in the same order and with the same things left out as `find_ancestors` on the Mac. **Not deployed yet.**

| Seed | Answer |
|---|---|
| an image of the library, by `image_id` or as the very same file | the full search (`ok`) |
| a new picture | `not_yet_indexed`: only the Mac can turn it into a vector; save it to the library, it works after the next sync |
| a phrase | `degraded_text`: matched by words in notes and captions, not by meaning. A bank of ready-made phrases was measured and lost too much (CEN-72) |

Fewer than asked with `pool_exhausted: true`: Vectorize gives at most 100 neighbours, and what was left out used them up.

## What is stored there

Per image: id, thumbnail of 320 px, vector, notes, caption, scores, date, the web address it was saved from (without keys or logins), the *name* of its folder, Drive id if known. Never a full path, never an original, nothing
that was ever under `proj-securestore`. By default the 6,510 images the free tier holds (5M numbers / 768): first those with a note, a board or a use, then the newest.
The copy can be deleted and filled again. Only feedback and boards are born there; every sync fetches them first.

Free tier, measured with 6,510 images on a local D1: first fill about 20,000 rows written plus one per thumbnail (100,000 a day are free), a sync without changes 6 written and 13,000 read,
one answer about 220 read (a phrase 16,000; 5 million a day are free).

## Put it online (once, needs the Cloudflare login)

```bash
cd hosted && npx wrangler vectorize create muser --dimensions=768 --metric=cosine
```
```bash
npx wrangler d1 create muser
```
Put the `database_id` it prints into `wrangler.toml`, then:
```bash
npx wrangler d1 execute muser --remote --file schema.sql
```
Make one token for the Mac (`push`) and one per agent (`read`). This prints a token and the entry for it; run it once per name:
```bash
python3 -c 'import hashlib,json,secrets,sys; t=secrets.token_urlsafe(32); print("token:", t); print(json.dumps({sys.argv[1]: {"sha256": hashlib.sha256(t.encode()).hexdigest(), "role": sys.argv[2]}}))' lappy-heavy push
```
Join the entries into one JSON object and give that as the secret (only hashes are stored; taking an entry out ends that token):
```bash
npx wrangler secret put TOKENS
```
```bash
npx wrangler deploy
```

## Fill it, and keep it filled (on the Mac)

```bash
muser records --out ~/.muser/records.jsonl && muser export-replica ~/.muser/records.jsonl --out ~/.muser/replica.jsonl --vectors ~/.muser/replica-vectors.jsonl
```
```bash
MUSER_HOSTED_TOKEN=... muser sync-hosted ~/.muser/replica.jsonl --vectors ~/.muser/replica-vectors.jsonl --to https://muser-hosted.<account>.workers.dev
```
It sends only what changed, goes on where it stopped, and refuses to delete over half of the copy without `--allow-shrink`.

## Use it

- MCP: `https://.../mcp`, header `Authorization: Bearer <token>`: `find_ancestors`, `record_feedback`, `save_board`, `open_board`, `list_boards`, `index_info`. claude.ai itself wants an OAuth login, which this does not have yet;
  Claude Code and other clients that can send a header work.
- HTTP: `POST /api/ancestors` (`image_id` | `image_b64` | `text`, `k`, `context`, `exclude`, `max_junk`, `min_aesthetic`, `allow_nsfw`), `POST /api/feedback`, `GET|POST /api/boards`, `GET /api/boards/<id>`, `GET /api/status`.
- Thumbnail links work without a token, for one day.

## Another model

A copy holds vectors of one model. For another one make a new Vectorize index and D1 database with its number of dimensions, change `wrangler.toml`, deploy and sync.

## Tests

`npm test` here (the Worker) and `pytest tests/test_hosted.py` (sync against the Worker), on stand-ins for D1 and Vectorize; Node 22.13 or later. Not tested: the real Vectorize, which needs
the account. It takes in changes with a delay of seconds, so an image may be missing from answers right after a sync.
