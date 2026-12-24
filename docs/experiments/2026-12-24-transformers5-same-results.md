# transformers 4.57.6 -> 5.27.1: does Muser still give the same numbers?

2026-12-24 (CEN-262). 30 pictures (24 COCO photos; grey, transparent, palette, 40x30, 2400x200 and 150x1800 versions of six of them) and 5 queries, real weights, CPU,
the same torch 2.12.0 on both sides. The scorers store 0 when a batch fails, so a break would not show by itself: hence this comparison.

| What | Old against new |
|---|---|
| `siglip2-b` (default), images and text | identical, bit for bit |
| `clip-b32` | text identical; images cosine 0.99996 or better |
| PickScore, Marqo NSFW | identical |
| Falconsai NSFW, AdamCodd NSFW | at most 0.0025 and 0.0005 apart (0 to 1 scale) |
| BLIP cluster captions | 30 of 30 the same |
| Aesthetic v2.5 | shifted, because `SiglipImageProcessor` now resizes in another way; with `SiglipImageProcessorPil` the pixels are identical. Fixed in `score.py`. Its small last layer could not be downloaded there, so the backbone was compared |
| `jina-clip-v2` (optional) | **stops working**: Jina's own model code imports what version 5 removed. It now says so |
| `embeddinggemma-2` (new, optional) | runs; needs version 5 |

Not run: `jina-v4`, `jina-v4-mlx`, `siglip2-so400m` and `siglip2-giant` (same code as `siglip2-b`), HPS v2.1 (does not use transformers for the image), faces, a Mac GPU.

The default stays `siglip2-b`. A library indexed before this change does not need a new index.
