"""export-replica (CEN-78): deterministic JSONL replica of exportable image records. Pure stdlib."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from muser.imagerecord import exportable, validate


def load_records(src) -> list[dict]:
    src = Path(src)
    files = sorted(src.glob("*.jsonl")) if src.is_dir() else [src]
    out = []
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def build_replica(records: list[dict]) -> tuple[str, dict]:
    """Return (jsonl text, stats). Sorted by image_id, dup ids keep the last, canonical JSON."""
    by_id, skipped_excluded, invalid = {}, 0, 0
    for r in records:
        if not exportable(r):
            skipped_excluded += 1
            continue
        if validate(r):
            invalid += 1
            continue
        by_id[r["image_id"]] = r
    lines = [json.dumps(by_id[i], sort_keys=True, ensure_ascii=False, separators=(",", ":")) for i in sorted(by_id)]
    text = "".join(l + "\n" for l in lines)
    return text, {"exported": len(by_id), "excluded": skipped_excluded, "invalid": invalid}


def export_replica(src, out, runlog=None) -> dict:
    text, stats = build_replica(load_records(src))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    unchanged = out.exists() and out.read_text() == text
    if not unchanged:
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(out)
    stats["unchanged"] = unchanged
    runlog = Path(runlog) if runlog else out.with_name(out.name + ".runlog")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with runlog.open("a") as f:
        f.write(f"{ts} export-replica out={out} exported={stats['exported']} excluded={stats['excluded']} "
                f"invalid={stats['invalid']} unchanged={str(unchanged).lower()}\n")
    return stats
