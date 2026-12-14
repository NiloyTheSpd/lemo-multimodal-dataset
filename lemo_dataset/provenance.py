"""Hashing, per-file licensing (LICENSE + REUSE.toml rules), provenance."""
from __future__ import annotations

import fnmatch
import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Styles whose demo narration was made with online TTS and is excluded from the
# films' CC BY 4.0 grant (repo LICENSE, "Six voice tracks are excluded...").
VOICE_EXCLUDED_SLUGS = {
    "chalkboard",          # Chalkboard (Edge TTS)
    "circuit-board",       # Circuit Board (Edge TTS)
    "desktop-flythrough",  # Tabletop App Flythrough (Edge TTS)
    "isometric-picture-book",  # Isometric People Scene (Edge TTS)
    "printed-long-take",   # Scratchboard Long Take (Edge TTS)
    "news-package",        # Broadcast News Package (Doubao TTS)
}

REPOSITORY = "lemomo-ai/lemo-opuscar"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class LicenseDecision:
    spdx: str
    research: bool
    commercial: bool
    flags: list = field(default_factory=list)


def classify_path(relpath: str, text_hint: str | None = None) -> LicenseDecision:
    """LICENSE rules 2-4 for a repo-relative path (before REUSE overrides)."""
    p = relpath.replace("\\", "/")
    low = p.lower()
    hint = (text_hint or "").lower()
    if "clawd" in low or "clawd" in hint:
        return LicenseDecision("LicenseRef-Clawd", False, False, ["clawd_no_license"])
    if p.endswith(".md") or "/prompts/" in p or p.endswith("style_suffix.txt"):
        return LicenseDecision("CC-BY-NC-4.0", True, False, ["noncommercial_docs"])
    if p.endswith(".srt") or p.endswith("poster.jpg") or "/stills/" in p:
        return LicenseDecision("CC-BY-4.0", True, True, [])
    return LicenseDecision("MIT", True, True, [])


def load_reuse_overrides(repo: Path) -> list[dict]:
    """Parse REUSE.toml annotations (last matching rule wins, REUSE semantics)."""
    f = Path(repo) / "REUSE.toml"
    if not f.exists():
        return []
    data = tomllib.loads(f.read_text(encoding="utf-8"))
    out = []
    for ann in data.get("annotations", []):
        paths = ann.get("path", [])
        if isinstance(paths, str):
            paths = [paths]
        out.append({"paths": paths, "spdx": ann.get("SPDX-License-Identifier", ""),
                    "copyright": ann.get("SPDX-FileCopyrightText", "")})
    return out


def apply_reuse_overrides(decision: LicenseDecision, relpath: str, overrides: list[dict]) -> LicenseDecision:
    p = relpath.replace("\\", "/")
    matched = None
    for ov in overrides:
        for pat in ov["paths"]:
            if fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(p, pat.rstrip("/**")):
                matched = ov
    if not matched or not matched["spdx"]:
        return decision
    spdx = matched["spdx"]
    flags = list(decision.flags)
    research = decision.research
    commercial = decision.commercial
    if "LicenseRef-Clawd" in spdx:
        flags.append("clawd_no_license"); research = commercial = False
    if "LicenseRef-ThirdPartyMarks" in spdx:
        flags.append("third_party_marks")
    if "NC" in spdx and "CC-BY-NC" in spdx:
        commercial = False; flags.append("noncommercial_docs")
    if "NOASSERTION" in spdx or spdx.startswith("LicenseRef-") and "Clawd" not in spdx and "ThirdParty" not in spdx:
        flags.append("license_unverified"); commercial = False
    return LicenseDecision(spdx, research, commercial, flags)


def style_voice_excluded(slug: str) -> bool:
    return slug in VOICE_EXCLUDED_SLUGS
