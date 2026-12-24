// Standalone UI preview — renders the real gallery with mock data so the look
// and interactions can be iterated on in a browser (Vite dev server, HMR)
// without an MCP host or the embedding backend. Run with `bun run dev:ui`.

import { createGallery, type Hit } from "./gallery";
import redCircle from "./sample/red-circle.png";
import blueSquare from "./sample/blue-square.png";
import greenTriangle from "./sample/green-triangle.png";
import yellowStar from "./sample/yellow-star.png";
import purpleHeart from "./sample/purple-heart.png";

const FOLDER = "/demo/sample-images";

const SAMPLE: Hit[] = [
  {
    path: `${FOLDER}/red-circle.png`,
    score: 0.29,
    thumb: redCircle,
    dupe_count: 3,
    dupes: [
      `${FOLDER}/red-circle.png`,
      `${FOLDER}/backup/red-circle.png`,
      `${FOLDER}/archive/2024/red-circle-copy.png`,
    ],
    dupeThumbs: {
      [`${FOLDER}/red-circle.png`]: redCircle,
      [`${FOLDER}/backup/red-circle.png`]: redCircle,
      [`${FOLDER}/archive/2024/red-circle-copy.png`]: redCircle,
    },
  },
  { path: `${FOLDER}/blue-square.png`, score: 0.27, thumb: blueSquare },
  { path: `${FOLDER}/green-triangle.png`, score: 0.26, thumb: greenTriangle },
  { path: `${FOLDER}/yellow-star.png`, score: 0.25, thumb: yellowStar },
  { path: `${FOLDER}/purple-heart.png`, score: 0.24, thumb: purpleHeart },
].map((h, i) => ({
  // Mock aesthetic scores so the blend control visibly re-ranks in the preview.
  // Intentionally inverse-ish to `score` (the lowest-relevance item is the most
  // "aesthetic") so dialing up an aesthetic metric clearly reorders the grid.
  ...h,
  aesthetic_v2: 0.2 + i * 0.15,
  pickscore: 0.9 - i * 0.12,
  aesthetic_v25: 0.5,
  hps_v21: i % 2 === 0 ? 0.8 : 0.3,
  aesthetic: 0.4,
}));

// Naive keyword ranking against the filename so the search box feels live.
function mockSearch(query: string): Hit[] {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  return SAMPLE.map((h) => {
    const name = h.path.toLowerCase();
    const matches = terms.filter((t) => name.includes(t)).length;
    const score = Math.min(0.45, 0.18 + matches * 0.12 + Math.random() * 0.04);
    return { ...h, score };
  }).sort((a, b) => b.score - a.score);
}

const gallery = createGallery({
  onSearchText: (query) => {
    gallery.setStatus("Searching… (mock)");
    setTimeout(() => gallery.render({ mode: "text", folder: FOLDER, query, results: mockSearch(query) }), 150);
  },
  onSearchColor: ({ hex }) => {
    gallery.setStatus(`(preview) color ${hex}`);
    setTimeout(() => gallery.render({ mode: "color", folder: FOLDER, query: hex, results: SAMPLE }), 150);
  },
  onSearchImage: ({ filename }) => {
    gallery.setStatus(`(preview) similar to ${filename}`);
    setTimeout(() => gallery.render({ mode: "image", folder: FOLDER, query: filename, results: SAMPLE }), 150);
  },
  onLoadFolders: async () => [FOLDER, `${FOLDER}/backup`, `${FOLDER}/archive/2024`],
  onSelect: (hit) => gallery.setStatus(`(preview) selected ${hit.path}`),
  onReveal: (path) => gallery.setStatus(`(preview) reveal ${path}`),
});

// ?ancestors shows the cards of find_ancestors.
if (new URLSearchParams(location.search).has("ancestors")) {
  const facts = { from: "ideas-stairs", date: "2026-03-02" };
  gallery.render({
    mode: "board",
    title: "Ancestors of red-circle.png",
    folder: FOLDER,
    query: "",
    results: SAMPLE.map((h, i) => ({
      ...h,
      card: {
        ...facts,
        why: ["the low light on the stairs", "strong contrast", null][i % 3] ?? null,
        why_by: ["conner", "agent", null][i % 3] ?? null,
        inferred: i % 3 === 2 ? "inference: no why was saved" : null,
        now: `close to the seed (${h.score}); not shown before`,
        source: i % 2 ? null : { source_url: "https://www.pinterest.com/pin/1/", platform: "pinterest" },
        tie: i % 2 ? null : 'on the board "Gate" (2026-04-01)',
      },
    })),
  });
} else {
  gallery.render({ mode: "text", folder: FOLDER, query: "a red circle", results: SAMPLE });
}
