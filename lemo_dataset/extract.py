"""Repository/style extraction: catalog discovery, STYLE.md / DEMO.md parsing,
complete demo-code collection (text inlined, binaries inventoried + hashed)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .provenance import apply_reuse_overrides, classify_path, load_reuse_overrides, sha256_file

TEXT_EXTS = {".html", ".htm", ".css", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".py", ".sh",
             ".json", ".md", ".txt", ".svg", ".xml", ".yaml", ".yml", ".csv", ".srt", ".toml", ".css"}
LANG = {".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".html": "html",
        ".htm": "html", ".css": "css", ".py": "python", ".sh": "shell", ".json": "json",
        ".md": "markdown", ".svg": "svg", ".srt": "srt", ".csv": "csv", ".yaml": "yaml",
        ".yml": "yaml", ".toml": "toml", ".txt": "text"}


def discover_styles(repo: str | Path) -> list[dict]:
    """Authoritative style list = styleboard/catalog.json (99 entries).
    Directories on disk are cross-checked so nothing is silently missed."""
    repo = Path(repo)
    catalog = json.loads((repo / "styleboard" / "catalog.json").read_text(encoding="utf-8"))
    films = {}
    fr = repo / "styleboard" / "films_repo.json"
    if fr.exists():
        films = json.loads(fr.read_text(encoding="utf-8")).get("films", {})
    on_disk = {p.name for p in (repo / "styles").iterdir() if p.is_dir()}
    out = []
    for entry in catalog:
        slug = entry["slug"]
        out.append({
            "slug": slug, "name": entry.get("en", slug), "name_cn": entry.get("cn", ""),
            "film_title": entry.get("film", ""), "duration_catalog_sec": entry.get("dur"),
            "dir_present": slug in on_disk,
            "film_720p": films.get(slug),  # {bytes, sha256} when known
        })
    return out


def _headings(md: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"^#{1,4}\s+(.+)$", md, re.M)]


def _hex_colors(text: str) -> list[str]:
    seen = []
    for m in re.findall(r"#[0-9a-fA-F]{6}\b", text):
        u = m.upper()
        if u not in seen:
            seen.append(u)
    return seen[:12]


def parse_style_md(text: str) -> dict:
    return {"headings": _headings(text), "palette_hexes": _hex_colors(text), "chars": len(text)}


def parse_demo_md(text: str) -> dict:
    beats = re.findall(r"^\|\s*([^|]{2,60}?)\s*\|", text, re.M)
    return {"headings": _headings(text), "table_first_col": [b.strip() for b in beats][:20],
            "chars": len(text)}


def collect_code_files(style_dir: str | Path, repo: str | Path | None = None) -> dict:
    """Complete demo/ tree. Text files inlined verbatim; binaries inventoried
    with sha256 (never silently omitted). Style-level .srt/.json included."""
    style_dir = Path(style_dir)
    slug = style_dir.name
    overrides = load_reuse_overrides(Path(repo)) if repo else []
    text_files, binaries = [], []

    def add(p: Path, rel: str):
        decision = apply_reuse_overrides(classify_path(rel), rel, overrides)
        rec = {"path": rel, "sha256": sha256_file(p), "size_bytes": p.stat().st_size,
               "license": decision.spdx, "license_flags": decision.flags,
               "research_eligible": decision.research, "commercial_eligible": decision.commercial}
        if p.suffix.lower() in TEXT_EXTS:
            try:
                content = p.read_text(encoding="utf-8")
                rec.update(language=LANG.get(p.suffix.lower(), "text"), content=content)
                text_files.append(rec)
                return
            except UnicodeDecodeError:
                pass
        rec["binary"] = True
        binaries.append(rec)

    demo = style_dir / "demo"
    if demo.exists():
        for p in sorted(demo.rglob("*")):
            if p.is_file() and ".git" not in p.parts:
                add(p, f"styles/{slug}/demo/{p.relative_to(demo).as_posix()}")
    for p in sorted(style_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in TEXT_EXTS and p.name not in ("STYLE.md", "DEMO.md"):
            add(p, f"styles/{slug}/{p.name}")
    return {"text_files": text_files, "binaries": binaries}


def load_style(repo: str | Path, slug: str) -> dict:
    repo = Path(repo)
    sdir = repo / "styles" / slug
    style_md = (sdir / "STYLE.md").read_text(encoding="utf-8") if (sdir / "STYLE.md").exists() else ""
    demo_md = (sdir / "DEMO.md").read_text(encoding="utf-8") if (sdir / "DEMO.md").exists() else ""
    style_json = {}
    if (sdir / "style.json").exists():
        try:
            style_json = json.loads((sdir / "style.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            style_json = {}
    srt = (sdir / f"{slug}.srt")
    return {
        "slug": slug, "dir": str(sdir),
        "style_md": style_md, "demo_md": demo_md,
        "style_parsed": parse_style_md(style_md), "demo_parsed": parse_demo_md(demo_md),
        "style_json": style_json,
        "srt_path": str(srt) if srt.exists() else None,
        "poster_path": str(sdir / "poster.jpg") if (sdir / "poster.jpg").exists() else None,
        "has_style_md": bool(style_md), "has_demo_md": bool(demo_md),
        "has_demo_dir": (sdir / "demo").exists(),
    }
