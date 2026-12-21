---
made_by: "Conner Ward via Opus 5.5 2026"
---

# junk_model_v2: re-measuring and improving the Personal delete-candidate model

Read-only experiments on COPIES of the Muser Personal sidecars (never `~/.muser-personal`).
Nothing here deletes, trashes or moves a photo. Outputs that hold file paths or labels
(features, predictions, error lists, the label queue, the model pickle) stay in the work dir
and are never committed. Deterministic (`SEED = 20261221`; re-running `final.py` reproduces
`final.json` byte for byte). Set `OMP_NUM_THREADS=1` (the scripts do): multi-threaded
HistGradientBoosting hung on the dev machine.

```
W=/some/scratch/dir    # cp -c the sidecars + db/ in here first
uv run python scripts/junk_model/features.py   --work $W   # embeddings + 34 meta columns
HF_HUB_OFFLINE=1 uv run python scripts/junk_model/concepts.py --work $W   # 16 zero-shot prompts
cd scripts/junk_model
uv run python experiment.py --work $W   # baselines + candidates, grouped CV on DEV only
uv run python final.py      --work $W   # one TEST pass, error lists, v2 fit, label queue
```

## Evaluation design

- Labels: positive = delete flag (3,826 with an embedding); negative = `keep` (425, rescued from
  the worst-first Cleanup list) + bucket-labeled and not flagged (655, from the Evaluate sample).
  Labeled set is 78% positive; the corpus is not.
- Groups = album folder (30 labeled folders, mostly "Photos from YYYY"). A pre-registered rule
  (seeded folder shuffle, TEST = 18-32% of labels with >=150 negatives, no metric consulted)
  held out 12 folders: 887 labels (544 junk). Model choice used only GroupKFold(5) on the
  other 18 folders. TEST was scored once.
- CIs: cluster bootstrap over folder|capture-day (1,000 resamples), paired for differences.

## Aggregate results (TEST folders, 95% CI)

| | AUC | AP | P@0.7 | R@0.7 |
|---|---|---|---|---|
| June recipe (logreg on SigLIP, C=1), fit on DEV | 0.888 (0.848-0.919) | 0.934 (0.904-0.957) | 0.980 | 0.528 |
| v2 (spline-logreg emb+meta+concepts averaged with stacked HGB), fit on DEV | 0.917 (0.881-0.945) | 0.947 (0.924-0.965) | 0.961 | 0.588 |
| v2 minus June recipe (paired) | +0.029 (+0.003 to +0.061) | +0.014 (-0.000 to +0.031) | | |

Random (ungrouped) 5-fold CV of the June recipe on all labels gives AUC 0.950, P 0.986,
R 0.789 at 0.7: grouping by folder costs about 0.06 AUC and 15 to 25 recall points.
Precision on the labeled set is inflated by its 78% junk share; see the experiment doc.
