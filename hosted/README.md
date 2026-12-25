# Muser when the Mac is off (CEN-76)

A private Cloudflare Worker with a copy of the library's vectors, notes and small thumbnails. Give it an image of the library and it answers with about nine
ancestors, in the same order and with the same things left out as `find_ancestors` on the Mac. **Not deployed yet.**

| Seed | Answer |
|---|---|
| an image of the library, by `image_id` or as the very same file | the full search (`ok`) |
| a new picture | `not_yet_indexed`: only the Mac can turn it into a vector; save it to the library, it works after the next sync |
| a phrase asked before the last sync | the full search (`ok`): the Mac made its vector during that sync |
| any other phrase | `degraded_text`: matched by words in notes and captions, not by meaning, and kept so that the next sync makes its vector. A bank of ready-made phrases was measured and lost too much (CEN-72) |

For a phrase, images whose saved why or board note has all its words come first, at most half of the answer, with `found_by: "why"` and the note in `found_why`
(the same rule as on the Mac, `find_whys` in `muser/card.py`; words in a script without spaces, such as Chinese, are found only at the start of a run).

Fewer than asked with `pool_exhausted: true`: Vectorize gives at most 100 neighbours, and what was left out used them up.

## What is stored there

Per image: id, thumbnail of 320 px, vector, notes, caption, scores, date, the web address it was saved from (without keys or logins), the *name* of its folder, Drive id if known. Never a full path, never an original, nothing
that was ever under `proj-securestore`. By default the 6,510 images the free tier holds (5M numbers / 768): first those with a note, a board or a use, then the newest.
The phrases asked here are kept too, with their vectors.
The copy can be deleted and filled again (phrases then start from nothing). Only feedback, boards, captures and phrases are born there; every publish fetches them first.

Free tier, measured with 6,510 images on a local D1: first fill about 20,000 rows written plus one per thumbnail (100,000 a day are free), a sync without changes 6 written and 13,000 read,
one answer about 220 read (a phrase 16,000; 5 million a day are free).

## What it costs

$0 while it fits Cloudflare's free plan, and on that plan nothing can be billed: past a limit it refuses instead (limits read 2026-12-24). The thumbnails are rows in the D1 database `muser`
(table `thumbs`), nowhere else. At the 200,000-byte ceiling per thumbnail 6,510 of them would be 1.3 GB, over the 500 MB a free database holds; 22 repo screenshots made
the same way were 6 KB on average and 15 KB at most, which is 40 to 100 MB. Photographs are likely larger: the first `muser publish` on the real library gives the true number. On the paid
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

Put the address and the push token into `central/.env` as `MUSER_HOSTED_URL` and `MUSER_HOSTED_TOKEN`. Then:

```bash
muser publish
```
It takes in what was given to the hosted copy (feedback, boards, images, whys), renews the records and sends what changed. It goes on where it stopped, and refuses to delete over
half of the copy without `--allow-shrink`. The first run reads every image once; later ones only those that changed. The three steps also exist alone: `muser records`, `muser export-replica`, `muser sync-hosted`.

So that nobody has to think of it, let launchd run it every six hours. Save this as `~/Library/LaunchAgents/com.muser.publish.plist` with the real path of `muser` in it:
```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.muser.publish</string>
  <key>ProgramArguments</key><array><string>/PATH/TO/Muser/.venv/bin/muser</string><string>publish</string></array>
  <key>StartInterval</key><integer>21600</integer>
  <key>StandardOutPath</key><string>/tmp/muser-publish.log</string>
  <key>StandardErrorPath</key><string>/tmp/muser-publish.log</string>
</dict></plist>
```
```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.muser.publish.plist
```

**A new image given to the hosted copy** (`save_image`, at most 1.99 MB, a limit of D1) waits there. The next `muser publish` puts it into the first watched folder (`muser watch <folder>`; without
one it keeps waiting, and publish says so), the running service indexes it within about a minute, and the publish after that makes it findable here. A why for an image that is already here shows at once.
Publish once before deleting the copy: until then what was given to it exists only there. `captures_waiting` in the status counts it.

## Use it

- Agents: through the llm-wiki MCP, as `muser_find_ancestors`, `muser_save_image`, `muser_record_feedback`, `muser_save_board`, `muser_open_board`, `muser_list_boards`, `muser_index_info` (Conner, 2026-12-24).
  The wiki Worker calls the `wiki` entrypoint here over a service binding, which nothing on the internet can reach, and decides itself who may ask: only a connection that may read every wiki project.
  To turn it on, deploy this Worker, then set `MUSER_URL` and the `MUSER` binding in central-wiki-v2 `wrangler.production.toml` and deploy that one.
- MCP without the wiki: `https://.../mcp`, header `Authorization: Bearer <token>`, the same tools without `muser_`. For the Mac or a test; add a `read` entry to `TOKENS` if ever needed.
- HTTP: `POST /api/ancestors` (`image_id` | `image_b64` | `text`, `k`, `context`, `exclude`, `max_junk`, `min_aesthetic`, `allow_nsfw`), `POST /api/capture` (`image_b64` | `image_id`, `why`, `why_by`), `POST /api/feedback`, `GET|POST /api/boards`, `GET /api/boards/<id>`, `GET /api/status`.
- Thumbnail links work without a token, for one day.

## Another model

A copy holds vectors of one model. For another one make a new Vectorize index and D1 database with its number of dimensions, change `wrangler.toml`, deploy and sync.

## Tests

`npm test` here (the Worker) and `pytest tests/test_hosted.py` (sync against the Worker), on stand-ins for D1 and Vectorize; Node 22.13 or later. Not tested: the real Vectorize, which needs
the account. It takes in changes with a delay of seconds, so an image may be missing from answers right after a sync.
