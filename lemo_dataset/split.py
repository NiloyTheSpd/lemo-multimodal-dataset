"""Leakage-resistant splits: every record deriving from one demo lineage
(original demo + its frame reconstructions + synthetic variants) stays in a
single split. Assignment is a deterministic hash shuffle of lineage groups,
filled greedily to the target ratios."""
from __future__ import annotations

import hashlib


def lineage_of(record: dict) -> str:
    return record.get("lineage") or record.get("provenance", {}).get("source_style", "")


def grouped_split(records: list[dict], seed: int = 42, ratios=(0.90, 0.05, 0.05),
                  heldout_styles: set | None = None) -> dict:
    heldout_styles = set(heldout_styles or [])
    groups: dict[str, list] = {}
    for r in records:
        groups.setdefault(lineage_of(r), []).append(r)

    def rank(slug: str) -> str:
        return hashlib.sha256(f"{seed}:{slug}".encode()).hexdigest()

    order = sorted(groups, key=rank)
    total = len(records)
    targets = {"train": ratios[0] * total, "validation": ratios[1] * total,
               "test": ratios[2] * total}
    splits: dict[str, list] = {"train": [], "validation": [], "test": []}
    counts = {k: 0 for k in targets}
    for slug in order:
        if slug in heldout_styles:
            name = "test"
        else:
            # Assign to the split with the largest remaining deficit fraction.
            # (The old first-under-target rule put ALL pilot lineages in train
            # and overshot validation/test at small N; deficit assignment is
            # sane at any N while still keeping whole lineages together.)
            def deficit(k):
                return (targets[k] - counts[k]) / targets[k] if targets[k] > 0 else -1e9
            name = max(("train", "validation", "test"), key=deficit)
        splits[name].extend(groups[slug])
        counts[name] += len(groups[slug])
    return splits
