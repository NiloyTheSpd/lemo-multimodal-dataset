"""Exports: canonical raw JSONL + HF chat-format JSONL per split (+Arrow when
`datasets` is installed). HF lines carry real image content-parts and the
record lineage/task metadata; image tensors are produced at training time by
Qwen4VLProcessor from the referenced files (verified format, see compat.py)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .builders import to_hf_messages


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_hf(records: list[dict], out_dir: str | Path, data_root: str | Path) -> dict:
    out_dir = Path(out_dir)
    data_root = Path(data_root)
    by_split: dict[str, list] = {"train": [], "validation": [], "test": []}
    for r in records:
        by_split.setdefault(r.get("split", "train"), []).append(r)
    stats = {}
    for split, rs in by_split.items():
        hf_rows = []
        for r in rs:
            hf_rows.append({
                "messages": to_hf_messages(r, base_dir=str(data_root)),
                "images": [f"{data_root}/{v['image_path']}" for v in r.get("visual_inputs", [])],
                "id": r["id"], "task_type": r["task_type"], "style": r["style"]["slug"],
                "lineage": r.get("lineage", ""), "origin": r["provenance"].get("origin", ""),
            })
        _write_jsonl(out_dir / f"{split}.jsonl", hf_rows)
        _write_jsonl(out_dir / f"{split}_raw.jsonl", rs)
        stats[split] = {"records": len(rs),
                        "by_task": dict(Counter(r["task_type"] for r in rs)),
                        "by_origin": dict(Counter(r["provenance"].get("origin", "") for r in rs)),
                        "multimodal_records": sum(1 for r in rs if r.get("visual_inputs"))}
    stats["total_records"] = sum(v["records"] for v in stats.values())
    arrow_status = "skipped: datasets not installed (JSONL is canonical)"
    try:
        from datasets import Dataset  # type: ignore
        for split, rs in by_split.items():
            if not rs:
                continue
            rows = [{"messages": json.dumps(to_hf_messages(r, base_dir=str(data_root)), ensure_ascii=False),
                     "id": r["id"], "task_type": r["task_type"], "style": r["style"]["slug"]}
                    for r in rs]
            Dataset.from_list(rows).save_to_disk(str(out_dir / f"arrow_{split}"))
        arrow_status = "written (messages serialized as JSON strings)"
    except ImportError:
        pass
    stats["arrow"] = arrow_status
    (out_dir / "statistics.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats
