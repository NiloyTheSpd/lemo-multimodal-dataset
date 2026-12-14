"""Controlled synthetic expansion: deterministic mutations of an original
project (new on-screen title/subject, palette plate shift, duration) that
preserve the render(t) contract and remain browser-renderable because they
start from a working original. Always labeled synthetic — see README limits.
The same interface accepts future LLM-written variants (files in, files out)."""
from __future__ import annotations

import copy
import random
import re


def _hex_shift(hexcolor: str, rng: random.Random) -> str:
    h = hexcolor.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    def shift(v):
        return max(0, min(255, v + rng.randint(-48, 48)))
    return "#%02X%02X%02X" % (shift(r), shift(g), shift(b))


def mutate_project(code_files: list[dict], new_title: str | None = None,
                   old_title: str | None = None, palette_from: str | None = None,
                   palette_to: str | None = None, duration: float | None = None,
                   seed: int = 42, new_subject: str | None = None) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    out = copy.deepcopy(code_files)
    applied = []
    for f in out:
        c = f.get("content")
        if c is None:
            continue
        orig = c
        if new_title:
            c2, n = re.subn(r"(<title>)(.*?)(</title>)", rf"\g<1>{new_title}\g<3>", c, count=1, flags=re.I | re.S)
            if n: c, applied = c2, applied + [f"{f['path']}:title"]
            if old_title:
                c = c.replace(old_title, new_title)
        if palette_from and palette_to:
            c2 = re.sub(re.escape(palette_from), palette_to, c, flags=re.I)
            if c2 != c: c, applied = c2, applied + [f"{f['path']}:palette"]
        if duration:
            c2, n = re.subn(r"(window\.DUR\s*=\s*)[0-9]*\.?[0-9]+", rf"\g<1>{duration}", c, count=1)
            if n: c, applied = c2, applied + [f"{f['path']}:duration"]
        if c != orig:
            f["content"] = c
    origin = "synthetic_new_subject" if (new_title or new_subject) else "synthetic_mutation"
    desc = {"origin": origin, "seed": seed, "mutations": applied,
            "new_title": new_title, "new_subject": new_subject,
            "palette_from": palette_from, "palette_to": palette_to, "duration": duration}
    return out, desc


def find_dominant_hex(code_files: list[dict]) -> str | None:
    from collections import Counter
    cnt = Counter()
    for f in code_files:
        for m in re.findall(r"#[0-9a-fA-F]{6}\b", f.get("content") or ""):
            cnt[m.upper()] += 1
    return cnt.most_common(1)[0][0] if cnt else None


def shift_hex(hexcolor: str, seed: int) -> str:
    return _hex_shift(hexcolor, random.Random(seed))


def make_synthetic_plans(style: dict, code_files: list[dict], generation_cfg: dict,
                         seed: int = 42) -> list[dict]:
    """Deterministic per-style synthetic plans (targets from generation.yaml)."""
    targets = generation_cfg.get("per_style_targets", {})
    subjects = generation_cfg.get("new_subjects", [])
    slug = style["slug"]
    base_seed = seed + (abs(hash(slug)) % 10000)
    dom = find_dominant_hex(code_files)
    plans = []
    for i in range(int(targets.get("synthetic_new_subject", 3))):
        subj = subjects[(base_seed + i) % len(subjects)] if subjects else f"A new film in the {style.get('name', slug)} style"
        plans.append({"kind": "synthetic_new_subject", "new_title": subj, "new_subject": subj,
                      "palette_from": dom, "palette_to": shift_hex(dom, base_seed + i) if dom else None,
                      "seed": base_seed + i})
    for i in range(int(targets.get("synthetic_mutation", 2))):
        plans.append({"kind": "synthetic_mutation", "new_title": None,
                      "palette_from": dom, "palette_to": shift_hex(dom, base_seed + 100 + i) if dom else None,
                      "duration": None, "seed": base_seed + 100 + i})
    return plans
