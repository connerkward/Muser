// Muser MCP server: an MCP "app" that semantically searches an image library
// and renders the matches in an interactive gallery (ext-apps UI).
//
// THIN CLIENT ONLY. This server never loads a model or touches LanceDB. It
// proxies the warm Python embedded service (`muser serve`, http://127.0.0.1:7777),
// which owns the CLIP model + the LanceDB index. On a tool call we ensure the
// service is up (spawning it detached if needed), call /api/search, fetch a
// JPEG thumbnail per hit from /api/thumb (base64), and hand the results to the
// ext-app gallery UI to render.

import {
  registerAppResource,
  registerAppTool,
  RESOURCE_MIME_TYPE,
} from "@modelcontextprotocol/ext-apps/server";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import fs from "node:fs/promises";
import path from "node:path";
import { z } from "zod";
import {
  contactSheet,
  ensureService,
  folders,
  findAncestors,
  fullDataUri,
  findText,
  imageRecord,
  notYet,
  saveImage,
  getStatus,
  indexFolder,
  listBoards,
  openBoard,
  recordFeedback,
  saveBoard,
  search,
  searchColor,
  searchUpload,
  thumbDataUri,
  type Exclude,
  type Refinement,
  type SearchHit,
  type SearchResponse,
} from "./service";

const RESOURCE_URI = "ui://muser/search.html";
const UI_HTML = path.join(import.meta.dirname, "..", "dist", "ui", "search.html");

/** A gallery card: service hit + a base64 thumbnail the sandboxed UI can show. */
interface GalleryHit extends SearchHit {
  thumb: string | null;
  /** Large base64 preview (whole image, not cover-cropped) for the fullscreen
   *  lightbox. The sandboxed iframe can't fetch /api/image, so it's inlined. */
  full?: string | null;
  /** base64 thumb per duplicate path, so the sandboxed iframe (which can't
   *  reach /api/thumb) can render the click-into-duplicates modal inline.
   *  Dupes are byte-identical images, so every entry reuses the rep thumb. */
  dupeThumbs?: Record<string, string | null>;
}

/** Attach base64 thumbnails to a service response's hits.
 *
 *  The ext-app runs in a sandboxed iframe with no direct network access, so it
 *  cannot call /api/thumb itself. We therefore inline every thumbnail as a
 *  base64 data URI in structuredContent: the rep thumb for the card, plus a
 *  per-dupe-path thumb map for the duplicates modal. Because duplicates are
 *  byte-identical files, all dupe entries share the rep image (no extra fetches). */
async function attachThumbs(results: SearchHit[]): Promise<GalleryHit[]> {
  return Promise.all(
    results.map(async (h) => {
      // The card thumb (cover-cropped) and a large whole-image preview for the
      // fullscreen lightbox are both inlined as base64 — the sandboxed iframe
      // has no network access of its own.
      const [thumb, full] = await Promise.all([thumbDataUri(h.path), fullDataUri(h.path)]);
      const hit: GalleryHit = { ...h, thumb, full };
      if (h.dupes && h.dupes.length > 1) {
        // Same image on disk → reuse the rep thumb for every duplicate path.
        hit.dupeThumbs = Object.fromEntries(h.dupes.map((p) => [p, thumb]));
      }
      return hit;
    }),
  );
}

/** LLM-facing search context.
 *
 *  This block is appended to the tool result's `content` (the text the *model*
 *  reads) but deliberately NOT to `structuredContent` (what the gallery UI
 *  renders). So it gives the model better grounding for follow-up queries —
 *  index coverage, the active scope, the score spread, refinement chips, and a
 *  plain-language hint — without ever appearing in the user-facing gallery.
 *
 *  Uses only existing service endpoints (/api/status, /api/folders) plus the
 *  scores already returned, so it adds no new backend surface. */
async function buildLlmMeta(
  mode: string,
  query: string,
  folder: string,
  results: GalleryHit[],
  refinements: Refinement[] | undefined,
): Promise<string> {
  // Score the model actually saw — prefer the calibrated probability.
  const scores = results.map((h) => h.prob ?? h.score).filter((s) => typeof s === "number");
  let dist: { min: number; max: number; mean: number; spread: number } | null = null;
  if (scores.length) {
    const min = Math.min(...scores);
    const max = Math.max(...scores);
    const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
    dist = { min, max, mean, spread: max - min };
  }

  // Index coverage + scope, from endpoints this client already proxies.
  const [status, folderItems] = await Promise.all([
    getStatus().catch(() => null),
    folders().catch(() => [] as { folder: string; count: number }[]),
  ]);

  // A short, actionable hint string the model can lean on.
  const hints: string[] = [];
  hints.push(
    mode === "color"
      ? "scores reflect how much of the queried color(s) the image contains (LAB ΔE, not semantics)"
      : "scores are cosine similarity (calibrated probability when shown); higher = closer match",
  );
  if (dist) {
    if (results.length && dist.max < 0.2) {
      hints.push("top score is low — likely nothing in the index matches well; try rephrasing or indexing more folders");
    } else if (dist.spread < 0.03 && results.length > 3) {
      hints.push("scores are tightly clustered (low spread) — the query may be vague; suggest narrowing it");
    } else if (dist.spread > 0.15) {
      hints.push("wide score spread — the top few hits are clearly stronger than the tail");
    }
  }
  if (!results.length) {
    hints.push("no matches — index a folder with index_folder, or broaden the query/scope");
  }
  if (refinements?.length) {
    hints.push(
      "refinements are cluster labels common to the top hits — good 'you might also try' follow-up queries",
    );
  }

  const meta = {
    note: "LLM-only context — not shown to the user. Use it to craft better follow-up searches.",
    mode,
    query,
    scope: folder || "(whole library)",
    returned: results.length,
    indexed_total: status?.indexed ?? null,
    model: status?.model ?? null,
    indexed_folders: folderItems.slice(0, 12).map((f) => ({ folder: f.folder, count: f.count })),
    score_distribution: dist,
    refinements: refinements ?? [],
    hint: hints.join("; "),
  };
  return "muser_search_meta (LLM-only, hidden from user):\n" + JSON.stringify(meta, null, 2);
}

/** How many top results to pack into the LLM-facing contact sheet. A deliberate
 *  buffer below what's legibly resolvable in one 256px-cell montage, so cells
 *  stay readable and the token cost is a single image. The gallery
 *  (structuredContent) still shows ALL results — this only bounds what the model
 *  sees. */
const LLM_SHEET_MAX = 36;
/** How many top results to ALSO send as individual full-detail image blocks
 *  (after the sheet) for close reasoning. */
const LLM_DETAIL_COUNT = 3;
/** Fallback when the contact-sheet call fails: top-K individual thumbs. */
const LLM_FALLBACK_COUNT = 6;

/** An MCP image content block the host renders into the model's context. */
type ImageBlock = { type: "image"; data: string; mimeType: string };

/** Turn a base64 image data URI into an MCP image block, deriving the mimeType.
 *  Returns null if the URI is missing/unparseable. */
function dataUriToImageBlock(uri: string | null | undefined): ImageBlock | null {
  if (!uri) return null;
  const m = /^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/.exec(uri);
  if (!m || !m[1] || !m[2]) return null;
  return { type: "image", data: m[2], mimeType: m[1] };
}

/** Turn the top-K hits' small thumbnails into MCP image content blocks (used as
 *  the fallback path when the contact-sheet endpoint is unavailable). */
function llmPreviewImages(results: GalleryHit[], count: number): ImageBlock[] {
  const blocks: ImageBlock[] = [];
  for (const h of results.slice(0, count)) {
    const block = dataUriToImageBlock(h.thumb);
    if (block) blocks.push(block);
  }
  return blocks;
}

/** Build the gallery tool result shared by every search mode (text/color/image). */
async function galleryResult(
  mode: string,
  query: string,
  folder: string,
  results: GalleryHit[],
  refinements?: Refinement[],
  leftOut?: string,
) {
  const list = results.length
    ? results
        .map((h, i) => {
          const ai = typeof h.ai_pct === "number" ? `, AI ${h.ai_pct}%` : "";
          const w = h.found_why;
          const note = w ? `\n   found by its note (${w.provenance}, ${w.at.slice(0, 10)}): ${w.text}` : "";
          return `${i + 1}. ${h.path} (${((h.prob ?? h.score) * 100).toFixed(1)}%${ai})${note}`;
        })
        .join("\n")
    : leftOut
      ? `No matches left after leaving out what was already ${leftOut}. Try other words, or exclude="none".`
      : `No matches found. Index some images first with index_folder.${await notYet()}`;
  const meta = await buildLlmMeta(mode, query, folder, results, refinements);

  const content: Array<
    { type: "text"; text: string } | ImageBlock
  > = [{ type: "text", text: list }];

  // Give the *model* a visual of the matches so it can reason (pick the best,
  // notice query drift, suggest refinements). The user still sees every result
  // in the gallery via structuredContent.
  //
  // Primary: ONE numbered contact sheet of the top results — cells numbered
  // 1..N matching the result-list order — plus the top few as full-detail
  // thumbs for close reasoning. Costs one image + a handful, not one-per-result.
  if (results.length) {
    const sheetPaths = results.slice(0, LLM_SHEET_MAX).map((h) => h.path);
    const sheet = await contactSheet(sheetPaths, { cols: 6, cell: 256, max: LLM_SHEET_MAX });

    if (sheet) {
      content.push({
        type: "text",
        text:
          `Contact sheet of the top ${sheet.count} results below — cells are numbered ` +
          `1..${sheet.count} matching the result list order (use the numbers to refer to ` +
          `specific results).`,
      });
      content.push({ type: "image", data: sheet.base64, mimeType: "image/jpeg" });

      const detail = llmPreviewImages(results, LLM_DETAIL_COUNT);
      if (detail.length) {
        content.push({ type: "text", text: `Top ${detail.length} in detail:` });
        content.push(...detail);
      }
    } else {
      // Contact-sheet endpoint unavailable → previous behavior: top-K thumbs.
      const images = llmPreviewImages(results, LLM_FALLBACK_COUNT);
      if (images.length) {
        content.push({
          type: "text",
          text:
            `Top ${images.length} result${images.length === 1 ? "" : "s"} shown below as ` +
            `image${images.length === 1 ? "" : "s"} (for your visual reference; the user sees the full gallery).`,
        });
        content.push(...images);
      }
    }
  }

  // Hidden-from-user, LLM-facing context block — kept last.
  content.push({ type: "text", text: meta });

  return {
    // structuredContent drives the gallery UI — no _meta here, so it never renders.
    structuredContent: { mode, folder, query, results },
    content,
  };
}

/** Shared by the three search tools. */
const CONTEXT_INPUT = {
  context: z
    .string()
    .optional()
    .describe(
      "Project or session name. Results then leave out images rejected in it (see record_feedback), and what " +
        "this search returns is remembered as seen.",
    ),
  exclude: z
    .enum(["rejected", "seen", "none"])
    .optional()
    .describe("With a context: leave out 'rejected' images (default), everything already 'seen', or 'none'."),
};

/** What a search left out, for the message when nothing remains. */
const leftOut = (context?: string, exclude: Exclude = "rejected") =>
  context && exclude !== "none" ? `${exclude} in "${context}"` : undefined;

/** Remember a search's results as seen in its context. A failure here never costs the search. */
async function markSeen(context: string | undefined, results: SearchHit[]): Promise<void> {
  if (context && results.length) {
    await recordFeedback(context, "seen", results.map((h) => h.path)).catch(() => undefined);
  }
}

export function createServer(): McpServer {
  const server = new McpServer({ name: "muser", version: "0.2.0" });

  // ---- App tool: opens the gallery UI ---------------------------------------
  registerAppTool(
    server,
    "search_images",
    {
      title: "Search images",
      description:
        "Semantically search your image library by natural-language description and open a visual " +
        "gallery of the best matches. Images whose saved why or board note has all the words come first, marked as " +
        "found by their note. Searches the whole index by default; pass a folder only to " +
        "scope/ensure indexing of a specific folder first. Optional filters: ai_min (keep only " +
        "results whose AI-generated likelihood %% is at least this), sort ('ai' = most-AI-likely " +
        "first, 'ai_asc' = least), and min_short_side / max_long_side resolution bounds in px. " +
        "Multi-concept: separate concepts with commas (e.g. 'car, snow') to combine them as " +
        "separate vectors, and prefix one with '-' to subtract it ('car, -person'); the `match` " +
        "param picks how comma concepts combine.",
      inputSchema: {
        folder: z
          .string()
          .optional()
          .describe("Optional absolute folder path to index before searching. Omit to search the whole library."),
        query: z.string().describe("Natural-language description; use commas for multiple concepts ('car, snow'), '-' to subtract ('car, -person')"),
        match: z
          .enum(["blend", "all"])
          .optional()
          .describe("How comma-separated concepts combine: 'blend' (sum vectors, looser; default) or 'all' (each concept must be strongly present — intersection)."),
        k: z.number().optional().describe("How many results to return (default 24)"),
        ai_min: z
          .number()
          .optional()
          .describe("Show only AI: keep results with AI-generated likelihood % >= this."),
        ai_max: z
          .number()
          .optional()
          .describe("Remove AI: drop results with AI-generated likelihood % above this (e.g. 30 hides likely-AI images)."),
        sort: z
          .enum(["ai", "ai_asc"])
          .optional()
          .describe("Reorder by AI-likelihood: 'ai' = most-AI first, 'ai_asc' = least-AI first. Omit for relevance order."),
        min_short_side: z.number().optional().describe("Only images whose shorter side is at least this many px"),
        max_long_side: z.number().optional().describe("Only images whose longer side is at most this many px"),
        ...CONTEXT_INPUT,
      },
      _meta: { ui: { resourceUri: RESOURCE_URI } },
    },
    async ({ folder, query, k, ai_min, ai_max, sort, match, min_short_side, max_long_side, context, exclude }) => {
      await ensureService();
      if (folder) {
        // Ensure the requested folder is in the index before searching it.
        await indexFolder(folder, true).catch(() => undefined);
      }
      const count = k ?? 24;
      const { results, refinements } = await search(query, count, folder, {
        ai_min,
        ai_max,
        sort,
        match,
        min_short_side,
        max_long_side,
        context,
        exclude,
      });
      await markSeen(context, results);
      return galleryResult("text", query, folder ?? "", await attachThumbs(results), refinements, leftOut(context, exclude));
    },
  );

  // ---- App tool: color-palette search (no model) ----------------------------
  registerAppTool(
    server,
    "search_by_color",
    {
      title: "Search by color",
      description:
        "Rank images by how much of one or more colors they contain (LAB color-palette " +
        "index — separate from the semantic model, fully local). Opens the same gallery.",
      inputSchema: {
        hex: z
          .string()
          .describe("One or more comma-separated #rrggbb colors, e.g. '#c83c3c' or '#3a7bd5,#e8d44a'"),
        mode: z
          .enum(["all", "any"])
          .optional()
          .describe("With multiple colors: 'all' (default) requires every color present; 'any' best single match."),
        folder: z.string().optional().describe("Optional folder path to scope results to."),
        k: z.number().optional().describe("How many results to return (default 24)"),
        ...CONTEXT_INPUT,
      },
      _meta: { ui: { resourceUri: RESOURCE_URI } },
    },
    async ({ hex, mode, folder, k, context, exclude }) => {
      await ensureService();
      const { query, results, refinements } = await searchColor(
        hex, k ?? 24, folder, mode ?? "all", context, exclude,
      );
      await markSeen(context, results);
      return galleryResult("color", query, folder ?? "", await attachThumbs(results), refinements, leftOut(context, exclude));
    },
  );

  // ---- App tool: reverse image search (image-to-image "find similar") -------
  registerAppTool(
    server,
    "search_similar",
    {
      title: "Reverse image search",
      description:
        "Reverse image search: given a query image, find the visually similar images in the " +
        "user's indexed library (image-to-image embedding kNN — NOT a web search; it looks " +
        "only inside the local Muser index). Pass the image bytes as base64; results open in " +
        "the gallery ranked by visual similarity. In the gallery UI this is the 'Reverse image' " +
        "tab, where the user can also drag-and-drop or pick an image directly.",
      inputSchema: {
        image_base64: z.string().describe("Base64-encoded image bytes (no data: prefix)."),
        filename: z.string().optional().describe("Original filename (for logging only)."),
        folder: z.string().optional().describe("Optional folder path to scope results to."),
        k: z.number().optional().describe("How many results to return (default 24)"),
        ...CONTEXT_INPUT,
      },
      _meta: { ui: { resourceUri: RESOURCE_URI } },
    },
    async ({ image_base64, filename, folder, k, context, exclude }) => {
      await ensureService();
      const { results, refinements }: SearchResponse = await searchUpload(
        image_base64,
        filename ?? "upload.img",
        k ?? 24,
        folder,
        context,
        exclude,
      );
      await markSeen(context, results);
      return galleryResult(
        "image",
        `image: ${filename ?? "(uploaded)"}`,
        folder ?? "",
        await attachThumbs(results),
        refinements,
        leftOut(context, exclude),
      );
    },
  );

  // ---- Seed to ancestors (muser/ancestors.py) -------------------------------
  registerAppTool(
    server,
    "find_ancestors",
    {
      title: "Find ancestors",
      description:
        "Find what in the user's own library a new image or idea descends from, ready for a board. Give exactly one " +
        "seed: text, image_path, image_base64 (e.g. a fresh Pinterest save) or image_id. Returns about nine images, " +
        "nearest first, without copies, junk or NSFW, each with its stable id, file, date and any note on why it was " +
        "picked before. One call is enough: do not vary the query. Save the choice with save_board.",
      inputSchema: {
        text: z.string().optional().describe("A phrase"),
        image_path: z.string().optional().describe("An image file on the machine Muser runs on"),
        image_base64: z.string().optional().describe("The bytes of a new image, base64"),
        image_id: z.string().optional().describe("An image from an earlier answer or board (img_...)"),
        k: z.number().int().min(1).max(60).optional().describe("How many (default 9)"),
        folder: z.string().optional().describe("Only images under this directory"),
        min_aesthetic: z.number().optional().describe("Leave out images scored below this (aesthetic_v2)"),
        ...CONTEXT_INPUT,
      },
      _meta: { ui: { resourceUri: RESOURCE_URI } },
    },
    async ({ text, image_path, image_base64, image_id, ...rest }) => {
      await ensureService();
      const a = await findAncestors({ text, path: image_path, image_b64: image_base64, image_id, ...rest });
      const left = Object.entries(a.left_out).map(([why, n]) => `${n} ${why}`).join(", ");
      if (a.status !== "ok") {
        const why =
          a.status === "not_yet_indexed"
            ? "Nothing is indexed yet for the current model. Run index_folder first."
            : `Searched, but nothing is left to show${left ? ` (left out: ${left})` : ""}.${await notYet()}`;
        return { content: [{ type: "text", text: why }] };
      }
      await markSeen(rest.context, a.results);
      const lines = [`${a.results.length} ancestors${left ? ` (left out: ${left})` : ""}`];
      a.results.forEach((r, i) => {
        lines.push(`${i + 1}. ${r.image_id} · ${r.score.toFixed(3)} · ${r.file_date} · ${r.path}`);
        for (const w of r.why) lines.push(`   why (${w.provenance}, ${w.at.slice(0, 10)}): ${w.text}`);
        if (r.card.inferred) lines.push(`   ${r.card.inferred}`);
        if (r.card.source) lines.push(`   saved from: ${r.card.source.source_url}`);
        lines.push(`   now: ${r.card.now}${r.card.tie ? `. Connects: ${r.card.tie}` : ""}`);
        if (r.caption) lines.push(`   caption (derived): ${r.caption.text}`);
      });
      const content: Array<{ type: "text"; text: string } | ImageBlock> = [{ type: "text", text: lines.join("\n") }];
      const sheet = await contactSheet(a.results.map((r) => r.path), { cols: 3, cell: 384, max: LLM_SHEET_MAX });
      if (sheet) content.push({ type: "image", data: sheet.base64, mimeType: "image/jpeg" });
      const seed = text ?? image_id ?? image_path?.split(/[\\/]/).pop() ?? "new image";
      return {
        structuredContent: {
          mode: "board", folder: rest.folder ?? "", query: text ?? "", title: `Ancestors of ${seed}`,
          // the gallery shows the card; the list of whys is for the model
          results: await attachThumbs(a.results.map((r) => ({ ...r, why: null }))),
        },
        content,
      };
    },
  );

  server.tool(
    "find_text",
    "Images that have these words written in them: posters, screenshots, book pages. Exact words, not meaning. " +
      "Machine-read text can be wrong, and only images that were read are found; the answer says how many that is.",
    {
      words: z.string().describe("The words to look for, in any order"),
      folder: z.string().optional().describe("Only under this folder"),
      k: z.number().optional().describe("How many images at most (default 24)"),
    },
    async ({ words, folder, k }) => {
      await ensureService();
      const a = await findText({ q: words, k: String(k ?? 24), ...(folder ? { folder } : {}) });
      const lines = [
        `${a.results.length} found; ${a.read} of ${a.indexed} images have been read` +
          (a.read ? "" : " (the user can run `muser ocr`)"),
        ...a.results.map((r, i) => `${i + 1}. ${r.path}\n   ${r.line}`),
      ];
      const content: Array<{ type: "text"; text: string } | ImageBlock> = [{ type: "text", text: lines.join("\n") }];
      const sheet = a.results.length
        ? await contactSheet(a.results.map((r) => r.path), { cols: 3, cell: 384, max: LLM_SHEET_MAX })
        : null;
      if (sheet) content.push({ type: "image", data: sheet.base64, mimeType: "image/jpeg" });
      return { content };
    },
  );

  server.tool(
    "image_record",
    "Everything known about one image, as JSON: ids, where it was, every why, boards, use, derived scores. " +
      '`provenance` says where each field comes from; a "derived" caption or score is never the user\'s own thought.',
    {
      image_id: z.string().optional().describe("An id from an earlier answer or board (img_...)"),
      path: z.string().optional().describe("Or the path of an indexed image"),
    },
    async (q) => {
      await ensureService();
      const given = Object.fromEntries(Object.entries(q).filter(([, v]) => v));
      return { content: [{ type: "text", text: JSON.stringify(await imageRecord(given), null, 1) }] };
    },
  );

  // ---- Keep an image with its why (muser/ingest.py) -------------------------
  server.tool(
    "save_image",
    "Keep an image in the user's library with one line on why; it can be found at once. Give image_path (it stays " +
      "where it is) or image_base64 (saved into the watched folder).",
    {
      image_path: z.string().optional().describe("An image on the machine Muser runs on"),
      image_base64: z.string().optional().describe("The bytes of an image, base64"),
      why: z.string().optional().describe("One line on what it is kept for"),
      why_by: z.enum(["conner", "agent"]).optional().describe('"conner" only for the user\'s own words'),
    },
    async ({ image_path, image_base64, why, why_by }) => {
      await ensureService();
      const r = await saveImage({ path: image_path, image_b64: image_base64, why, actor: why_by ?? "agent" });
      const whys = r.why.map((w) => `\n  why (${w.provenance}): ${w.text}`).join("");
      return { content: [{ type: "text", text: `Saved ${r.image_id} · ${r.path}${whys}` }] };
    },
  );

  // ---- Feedback and boards (muser/feedback.py) ------------------------------
  server.tool(
    "record_feedback",
    "Remember that images were used or rejected in a project, so later searches with the same context do not " +
      "bring rejected ones back. The last word wins: marking a rejected image 'used' brings it back.",
    {
      context: z.string().describe("Project or session name, the same one given to the searches"),
      kind: z.enum(["seen", "used", "rejected"]),
      paths: z.array(z.string()).min(1).describe("Image paths as returned by a search"),
      note: z.string().optional().describe("Why"),
    },
    async ({ context, kind, paths, note }) => {
      await ensureService();
      const { recorded } = await recordFeedback(context, kind, paths, note);
      return { content: [{ type: "text", text: `Recorded ${recorded} image(s) as ${kind} in "${context}".` }] };
    },
  );

  server.tool(
    "save_board",
    "Save a final selection of images as a board: their order, a note on why each was picked, and the search it " +
      "came from. A saved board never changes and can be cited by its id. Its images are recorded as used.",
    {
      context: z.string().describe("Project or session name"),
      images: z
        .array(z.object({ path: z.string(), why: z.string().optional().describe("Why this image was picked") }))
        .min(1)
        .describe("The images in board order"),
      title: z.string().optional(),
      query: z.string().optional().describe("The text that was searched for"),
      seed_path: z.string().optional().describe("The image that was searched from, if any"),
    },
    async (board) => {
      await ensureService();
      const b = await saveBoard(board);
      return { content: [{ type: "text", text: `Saved ${b.board_id} (${b.image_ids.length} images).` }] };
    },
  );

  registerAppTool(
    server,
    "open_board",
    {
      title: "Open board",
      description: "Open a saved board in the gallery, exactly as it was saved. Find its id with list_boards.",
      inputSchema: { board_id: z.string() },
      _meta: { ui: { resourceUri: RESOURCE_URI } },
    },
    async ({ board_id }) => {
      await ensureService();
      const { board, results, missing } = await openBoard(board_id);
      const hits = await attachThumbs(results);
      const lines = results.map((h, i) => `${i + 1}. ${h.path}${h.why ? ` (${h.why})` : ""}`);
      if (missing.length) lines.push(`Not found on disk any more: ${missing.join(", ")}`);
      const content: Array<{ type: "text"; text: string } | ImageBlock> = [
        { type: "text", text: `${JSON.stringify(board, null, 2)}\n\n${lines.join("\n")}` },
      ];
      const sheet = await contactSheet(results.map((h) => h.path), { cols: 6, cell: 256, max: LLM_SHEET_MAX });
      if (sheet) content.push({ type: "image", data: sheet.base64, mimeType: "image/jpeg" });
      return {
        structuredContent: {
          mode: "board", folder: "", query: board.query ?? "", title: board.title ?? board.context_id, results: hits,
        },
        content,
      };
    },
  );

  server.tool(
    "list_boards",
    "List saved boards, newest first: id, project, title, date and number of images.",
    { context: z.string().optional().describe("Only this project's boards") },
    async ({ context }) => {
      await ensureService();
      const { boards } = await listBoards(context);
      const lines = boards.map(
        (b) => `${b.board_id} · ${b.context_id} · ${b.title ?? "(untitled)"} · ${b.created_at} · ${b.image_ids.length} images`,
      );
      return { content: [{ type: "text", text: lines.join("\n") || "No boards saved." }] };
    },
  );

  // ---- Utility: list indexed folders (drives the gallery's scope picker) -----
  server.tool(
    "list_folders",
    "List indexed folders (path + image count) — used to populate the gallery's folder-scope picker.",
    {},
    async () => {
      await ensureService();
      const items = await folders();
      return { content: [{ type: "text", text: JSON.stringify({ folders: items }, null, 2) }] };
    },
  );

  // ---- Callback / utility tools (proxy the service) -------------------------
  server.tool(
    "index_folder",
    "Index (or refresh) a folder of images in the Muser library so it becomes searchable.",
    {
      folder: z.string().describe("Absolute path to the image folder to index"),
      recursive: z.boolean().optional().describe("Descend into subfolders (default true)"),
    },
    async ({ folder, recursive }) => {
      await ensureService();
      const res = await indexFolder(folder, recursive ?? true);
      return {
        content: [
          {
            type: "text",
            text:
              `Indexed ${folder}: +${res.added} added, ${res.updated} updated, ` +
              `${res.removed} removed. ${res.total} images now searchable.`,
          },
        ],
      };
    },
  );

  server.tool(
    "index_info",
    "Report Muser library status: active model, available models, indexed image count, and db path.",
    {},
    async () => {
      const status = (await getStatus()) ?? (await ensureService());
      return { content: [{ type: "text", text: JSON.stringify(status, null, 2) }] };
    },
  );

  // ---- The UI resource: the built single-file gallery HTML ------------------
  registerAppResource(
    server,
    RESOURCE_URI,
    RESOURCE_URI,
    { mimeType: RESOURCE_MIME_TYPE },
    async () => {
      let html: string;
      try {
        html = await fs.readFile(UI_HTML, "utf-8");
      } catch {
        html =
          `<html><body><pre style="font:13px ui-monospace;padding:16px">` +
          `Muser UI not built. Run: bun run build:ui</pre></body></html>`;
      }
      return { contents: [{ uri: RESOURCE_URI, mimeType: RESOURCE_MIME_TYPE, text: html }] };
    },
  );

  return server;
}
