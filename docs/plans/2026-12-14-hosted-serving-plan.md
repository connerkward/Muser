# MUSER hosted serving: consolidated plan (CEN-72, 74-79)

Status: plan only, 2026-12-14. No deploys, no Cloudflare resources, no paid calls made.
Architecture (CEN-78, supersedes parity): lappy-heavy MUSER is sole producer and source of truth; a Cloudflare Worker + Vectorize + D1 is a disposable serving replica rebuilt from local. No local fallback, no parity suite.

## Order
1. CEN-79 record schema + validator (local, done as `muser/imagerecord.py`). Everything else keys on it.
2. CEN-78 local producer export: `muser export-replica` writes JSONL of records + vectors (+ concept-bank vectors) to a directory; `--rebuild` is idempotent. Local, no Cloudflare. Done except concept-bank vectors (waits on the step 3 encoder choice): `muser records --out R` (`muser/records.py`, CEN-79 producer), then `muser export-replica R --out X --vectors V`. Records do not yet fill note_ids, wiki_refs, tags or author.
3. CEN-72 encoder benchmark (concept-bank synthesis vs true text encoder, EmbeddingGemma-2, hosted SigLIP2 text, Modal). Needs real queries; local only until a hosted option is chosen. Gates the offline text path.
4. CEN-76 Worker + Vectorize + D1 + auth + Drive streaming (first Cloudflare work; needs Conner's account/token). Built and tested 2026-12-24 (`hosted/`, `muser sync-hosted`), not deployed: `hosted/README.md`. Thumbnails sit in D1 (no R2), originals are a Drive link, auth is one bearer token per agent, no concept bank (CEN-72 measured too large a loss).
5. CEN-74 retrieval endpoint and MCP `search_media` (seed image / image id / text -> ~9 ancestors). Local half done 2026-12-24: `POST /api/ancestors` (`muser/ancestors.py`), MCP `find_ancestors`; the Worker's side is in `hosted/`.
6. CEN-75 ingest watcher + capture-why + health/status endpoint. Local half done 2026-12-24: `muser watch`, `POST /api/capture`, `GET /api/ingest` (`muser/ingest.py`); publishing to the Worker: `muser publish` (2026-12-25), which also takes in images and whys given to the hosted copy.
7. CEN-77 feedback + boards write-back (queues down to producer per CEN-78). Local half done: `muser/feedback.py`, HTTP and MCP; the Worker's side is in `hosted/`, fetched back at each sync.

## What is left, in order (2026-12-25)
Everything that can be built and tested without the Mac and without Cloudflare is done. On lappy-heavy:
1. In the Muser checkout: `git pull && uv sync`, then `(cd mcp-ts && bun install && bun run build:ui)`, then `launchctl kickstart -k gui/$(id -u)/com.muser.serve`, and restart Claude Desktop.
2. `uv run muser watch <the drop folder>` (Conner names the folder). Drop an image with a text file of the same name beside it; after a minute `find_ancestors` with its words must return it (CEN-75).
3. `uv run muser records --out ~/.muser/records.jsonl` (reads every image once). Then see whether files carry their Drive id: `grep -c drive_file_id ~/.muser/records.jsonl`. If it says 0, look at one file inside the
   Drive folder with `xattr -l <file>`: the name of the attribute (`muser/source.py`, `DRIVE`) comes from knowledge of Google Drive for Desktop and was not checked on this Mac. Without it, hosted answers have no link to the original.
4. Give `find_ancestors` a fresh Pinterest image: nine viewable images within a minute (CEN-74). Reject two with a `context`, ask again: they stay away. Save a board, open it again (CEN-77). Every card says why, from where, why now, and what it connects to (CEN-79).
5. `uv run muser ocr` when the machine is free (hours; can be stopped).

With the Cloudflare permissions (Vectorize edit): `hosted/README.md` from top to bottom, then
6. `uv run muser publish`, and the LaunchAgent for it.
7. The wiki Worker's `MUSER` binding (README, "Use it"). `save_image` is new since that side was written: check that it hands on whatever tools this Worker lists, not a fixed list of names.
8. With the Mac asleep, step 4 again through `muser_find_ancestors`, the seed being an image of the library (CEN-76).
9. `muser publish`, delete the D1 database and the Vectorize index, make them again, `muser publish`, step 8 again (CEN-78).

## Shared contracts (single definition; items must not redefine)
**image_id**: `img_` + first 32 hex of sha256 of file bytes. Content-derived, so stable across moves/renames and identical for local and hosted. Drive file id and paths are attributes, not identity. Duplicate bytes = same id (hash dedupe, CEN-75).

**Provenance label** (every field value): one of `conner | harvested | derived | agent`.

**Image record** (JSON; schema_version 1; implemented in `muser/imagerecord.py`):
- identity: `image_id`, `content_hash` (full sha256), `drive_file_id`, `path_history[] {path, seen_at}`, `source {url, platform, author}`, `captured_at`, `capture_method`, `width`, `height`
- intent: `why[] {text, at, provenance}` (append-only timeline; first entry is the verbatim capture-why, never overwritten), `intended_project`, `capture_folder`, `harvested_context {caption, post_text, board}`
- ties: `note_ids[]`, `wiki_refs[]`, `related_image_ids[]`, `cluster_id`, `board_ids[]`, `session_id`
- perception (all provenance `derived`): `caption`, `ocr`, `tags[]`, `aesthetic`, `junk`, `nsfw`, `ai_likelihood`, `palette[]`, `embedding_model`, `embedding_version`
- excluded: `excluded` bool (true for proj-securestore; such records are never exported)
- use history is NOT in the record; it is derived from feedback events (below).

**Retrieval API** (Worker, `POST /search`; MCP `search_media` wraps it):
request `{seed: {image_b64 | image_id | text | concepts:[{phrase, weight}]}, k: 9, exclude_ids[], exclude_seen_in: session/project id, filters {min_aesthetic, max_junk, nsfw:false, cluster_dedupe:true}}`
response `{status: ok|not_yet_indexed|empty|offline|degraded_text, index_version, indexed_through, results:[{image_id, score, thumb_url, original_url, record(summary), explain{seed_sim, matched_concepts[], why_match, cluster, rediscovery}}]}`. Status is mandatory so never a silent empty (CEN-75). One result per `cluster_id`.

**Feedback event** (append-only; model-independent, keyed only by image_id): `{event_id, image_id, kind: seen|used|rejected, context_id (project/session), at, actor, note}`. **Board**: `{board_id, seed, query, index_version, model, image_ids[], why_notes{image_id:text}, created_at, context_id}`; boards are immutable once saved (reopen exactly as saved). Hosted writes queue to the producer for export (CEN-78).

## Needed from Conner
- CEN-72: approve benchmark query set (or let me sample real ones); pick encoder after results.
- CEN-76: Cloudflare account/API token scoped to Workers/Vectorize/D1; auth scheme (bearer token per agent vs Access); OK to deploy.
- CEN-75: the usual Drive drop folder path; how the one-line why is supplied (filename sidecar? companion .txt? a drop-form).
- CEN-74: Pinterest seed example for acceptance; thumbnail hosting choice (R2 is a new resource; else Worker resizes from Drive).
- CEN-77: confirm boards live in D1 + exported JSONL (no Notes integration yet).
- CEN-79: confirm the field list and image_id definition above.

## Conflicts / flags
- Free-tier limits: CEN-72 sizes ~6.5k vectors; CEN-79 full records plus thumbnails may exceed D1/R2 free limits; check before CEN-76.
- CEN-72 says originals streamed from Drive; CEN-74 wants "board-ready thumbnails" fast. Thumbnails need R2 or on-the-fly resize; decide.
- CEN-72 Vectorize holds the working set only; CEN-79 says every image has a record. Define: records for full corpus in local export, hosted holds working set only.
- CEN-72 hash id vs CEN-79 "stable ID" and Drive file id: this plan resolves with content hash id; a re-encoded copy is a different image (cluster handles near-dup).
- CEN-78 (no fallback) overrides CEN-76 "explicit degraded-mode error" only for local fallback; degraded_text status for offline text stays.
- CEN-77 "exclude seen" must not hide an image when seed is its own id; exclusions are request-level, not hard.
- CEN-74 forbids a ranker/feed; keep the retrieval to similarity + dedupe + filters only.
- Some CEN-72/78 agent-only text implies Conner offline is rare; encoder benchmark could show concept-bank is unnecessary if CEN-78 is accepted as-is (CEN-72 is then optional).
