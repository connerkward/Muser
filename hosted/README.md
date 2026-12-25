# Muser when the Mac is off (CEN-76)

A private Cloudflare Worker with a copy of the library's vectors, notes and small thumbnails. Give it an image of the library and it answers with about nine
ancestors, in the same order and with the same things left out as `find_ancestors` on the Mac. **Not deployed yet.**

| Seed | Answer |
|---|---|
| an image of the library, by `image_id` or as the very same file | the full search (`ok`) |
| a new picture | `not_yet_indexed`: only the Mac can turn it into a vector; save it to the library, it works after the next sync |
| a phrase asked before the last sync | the full search (`ok`): the Mac made its vector during that sync |
| any other phrase | `degraded_text`: matched by words in notes and captions, not by meaning, and kept so that the next sync makes its vector. A bank of ready-made phrases was measured and lost too much (CEN-72) |

Fewer than asked with `pool_exhausted: true`: Vectorize gives at most 100 neighbours, and what was left out used them up.

## What is stored there

Per image: id, thumbnail of 320 px, vector, notes, caption, scores, date, the web address it was saved from (without keys or logins), the *name* of its folder, Drive id if known. Never a full path, never an original, nothing
that was ever under `proj-securestore`. By default the 6,510 images the free tier holds (5M numbers / 768): first those with a note, a board or a use, then the newest.
The phrases asked here are kept too, with their vectors.
The copy can be deleted and filled again (phrases then start from nothing). Only feedback, boards and phrases are born there; every sync fetches feedback and boards first.

Free tier, measured with 6,510 images on a local D1: first fill about 20,000 rows written plus one per thumbnail (100,000 a day are free), a sync without changes 6 written and 13,000 read,
one answer about 220 read (a phrase 16,000; 5 million a day are free).

## What it costs

$0 while it fits Cloudflare's free plan, and on that plan nothing can be billed: past a limit it refuses instead (limits read 2026-12-24). The thumbnails are rows in the D1 database `muser`
(table `thumbs`), nowhere else. At the 200,000-byte ceiling per thumbnail 6,510 of them would be 1.3 GB, over the 500 MB a free database holds; 22 repo screenshots made
the same way were 6 KB on average and 15 KB at most, which is 40 to 100 MB. Photographs are likely larger: `muser sync-hosted` on the real library gives the true number. On the paid
plan storage above the 5 GB included for the whole account is $0.75 per GB a month.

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
Make one token, for the Mac (`push`). Agents need none: they come through the llm-wiki MCP (below). This prints the token and the entry for it:
```bash
python3 -c 'import hashlib,json,secrets,sys; t=secrets.token_urlsafe(32); print("token:", t); print(json.dumps({sys.argv[1]: {"sha256": hashlib.sha256(t.encode()).hexdigest(), "role": sys.argv[2]}}))' lappy-heavy push
```
Give the entry as the secret (only the hash is stored; taking it out ends that token):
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

- Agents: through the llm-wiki MCP, as `muser_find_ancestors`, `muser_record_feedback`, `muser_save_board`, `muser_open_board`, `muser_list_boards`, `muser_index_info` (Conner, 2026-12-24).
  The wiki Worker calls the `wiki` entrypoint here over a service binding, which nothing on the internet can reach, and decides itself who may ask: only a connection that may read every wiki project.
  To turn it on, deploy this Worker, then set `MUSER_URL` and the `MUSER` binding in central-wiki-v2 `wrangler.production.toml` and deploy that one.
- MCP without the wiki: `https://.../mcp`, header `Authorization: Bearer <token>`, the same tools without `muser_`. For the Mac or a test; add a `read` entry to `TOKENS` if ever needed.
- HTTP: `POST /api/ancestors` (`image_id` | `image_b64` | `text`, `k`, `context`, `exclude`, `max_junk`, `min_aesthetic`, `allow_nsfw`), `POST /api/feedback`, `GET|POST /api/boards`, `GET /api/boards/<id>`, `GET /api/status`.
- Thumbnail links work without a token, for one day.

## Another model

A copy holds vectors of one model. For another one make a new Vectorize index and D1 database with its number of dimensions, change `wrangler.toml`, deploy and sync.

## Tests

`npm test` here (the Worker) and `pytest tests/test_hosted.py` (sync against the Worker), on stand-ins for D1 and Vectorize; Node 22.13 or later. Not tested: the real Vectorize, which needs
the account. It takes in changes with a delay of seconds, so an image may be missing from answers right after a sync.
