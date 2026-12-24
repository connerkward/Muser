# CEN-72: concept-bank query synthesis vs the true text encoder

**Question:** how much text→image quality is lost if the query vector is a weighted average of
pre-embedded concept phrases instead of the text encoder's output?

**Setup:** `python -m eval.concept_bank embed` then `score --picks eval/concept_bank_picks.json`.
`siglip2-b`, COCO 2014 5k test (seed 0): 2,000 images, 1,000 one-caption queries. Bank: 3,000 words and
phrases mined from captions of the other 3,000 images. Linux CPU.

| query vector (1,000 queries) | recall@1 | recall@5 | recall@10 | top-9 shared with true encoder |
|---|---|---|---|---|
| true text encoder | 0.582 | 0.835 | 0.896 | 1.00 |
| bank phrases literally in the query | 0.299 | 0.587 | 0.703 | 0.49 |
| 1 nearest bank phrase (needs the encoder) | 0.103 | 0.315 | 0.480 | 0.39 |
| 5 nearest (needs the encoder) | 0.182 | 0.421 | 0.571 | 0.45 |
| closest non-negative mix to the true vector (needs the encoder) | 0.286 | 0.578 | 0.721 | 0.56 |

| query vector (first 60 queries) | recall@1 | recall@5 | recall@10 | top-9 shared |
|---|---|---|---|---|
| true text encoder | 0.517 | 0.750 | 0.817 | 1.00 |
| bank phrases literally in the query | 0.300 | 0.533 | 0.650 | 0.45 |
| **agent-picked weighted concepts** (the CEN-72 design) | 0.350 | 0.633 | 0.733 | 0.49 |

**Reading:** about half of the true encoder's top 9 is lost, and recall@1 falls by roughly 40%, even
with plain descriptive captions. Averaging keeps which things are present and drops how they relate.

**Limits**
- Not Conner's library or queries. Captions are literal; mood and abstract queries were not tested.
  Negation was not tested. Both are expected to be worse, but that is an expectation.
- The bank comes from the same caption style as the queries, which favours the concept bank.
- The agent picks are one model (Claude), written from the query text before any results, on 60
  queries only: differences of about 0.1 there are within noise. 200 of 218 picks were in the bank.
- The "needs the encoder" rows are diagnostics, not ceilings: matching the text vector is not the same
  as finding the image, and the agent picks beat the closest mix on recall@1 and @5.
- Alternatives (a) EmbeddingGemma-2, (b) hosted SigLIP2 text, (c) Modal were not evaluated.

**Recommendation:** do not make the concept bank the main offline text path. Evaluate (b) or (c), which
keep the same text encoder; image→image and cached query vectors are unaffected.
