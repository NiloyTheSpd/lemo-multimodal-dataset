"""Build canonical training records from an original demo.

Every original demo yields first-class records (spec section 6):
1 original_reconstruction (text)        4 timeline_understanding (frames+times)
2 multimodal_visual_reconstruction      5 code_understanding
3 style_understanding (frames)          6 style_transfer_new_subject (frames+new topic)
Visual inputs are REAL extracted frames (training derivatives where available,
paths relative to the dataset `data/` root). HF messages carry real
{"type":"image","image":path} parts for Qwen4VLProcessor — never filenames
passed off as images inside prose.
"""
from __future__ import annotations

import json
import re

from .provenance import REPOSITORY, style_voice_excluded
from .synthesize import find_dominant_hex, mutate_project, shift_hex
from .windows import FrameRef, assert_budget, frames_to_refs, make_windows, window_image_tokens

SYSTEM = ("You are Lemo-Opuscar, a filmmaker who builds deterministic films in code. "
          "Every film is a stateless render(t): window.DUR, window.render(t) drawing "
          "the complete frame for absolute time t, window.READY. No accumulated state, "
          "no unseeded randomness, no wall-clock timing.")


def _demo_rel(path: str, slug: str) -> str:
    for pre in (f"styles/{slug}/demo/", f"demo/"):
        if path.startswith(pre):
            return path[len(pre):]
    return path


def display_files(code_files: list[dict], slug: str) -> list[dict]:
    out = []
    for f in code_files:
        if "content" not in f:
            continue
        rec = {"path": _demo_rel(f["path"], slug), "language": f.get("language", "text"),
               "content": f["content"]}
        if f.get("sha256"):
            rec["sha256"] = f["sha256"]
        out.append(rec)
    return out


def _declared_dur(code_files: list[dict]):
    joined = "\n".join(f.get("content") or "" for f in code_files)
    m = re.search(r"(?:window\.)?DUR\s*[:=]\s*([0-9]*\.?[0-9]+)", joined)
    return float(m.group(1)) if m else None


def _excerpt(text: str, n: int = 2800) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    return t[:n]


def _frame_visual(f: dict) -> dict:
    path = f.get("train_image_path") or f"extracted_frames/{f['image_path']}"
    return {"timestamp_sec": f["timestamp_sec"], "image_path": path,
            "width": f.get("train_width", f.get("width", 1920)),
            "height": f.get("train_height", f.get("height", 1080)),
            "frame_id": f.get("frame_id", "")}


def _format_target(treatment: str, code_files: list[dict]) -> str:
    parts = [treatment.strip(), "\n## Complete implementation\n"]
    for f in code_files:
        parts.append(f"\n### File: {f['path']}\n```{f.get('language','')}\n{f['content']}\n```")
    parts.append("\n## Render\nServe the project folder, open index.html, wait for "
                 "window.READY, then call window.render(t) for any absolute t. "
                 "window.DUR is the film duration in seconds.")
    return "".join(parts)


def _base_record(style, task, idx, origin, commit, film_info, files, dur, w, h):
    slug = style["slug"]
    return {
        "id": f"{slug}__{task}__{idx:02d}",
        "task_type": task,
        "style": {"slug": slug, "name": style.get("name", slug)},
        "spec": {"width": w, "height": h, "fps": 24, "duration_sec": dur,
                 "render_contract": "stateless_render_t"},
        "prompt": {"user_request": "", "treatment": {}},
        "visual_inputs": [],
        "code_files": files,
        "media": {"original_video": (film_info or {}).get("path", ""),
                  "original_video_url": (film_info or {}).get("url", ""),
                  "source_tier": (film_info or {}).get("tier", ""),
                  "original_audio": ""},
        "provenance": {
            "repository": REPOSITORY, "commit": commit, "source_style": slug,
            "origin": origin,
            "license": "code: MIT; docs: CC-BY-NC-4.0; film/posters: CC-BY-4.0 (per-file in manifest)",
            "voice_track_excluded": style_voice_excluded(slug),
            "film_sha256": (film_info or {}).get("sha256", ""),
        },
        "validation": {},
        "lineage": slug,
    }


def build_original_records(style: dict, code_files: list[dict], frames: list[dict],
                           commit: str = "", film_info: dict | None = None,
                           frame_stats: dict | None = None, change_points: list | None = None,
                           new_subject: str | None = None, seed: int = 42,
                           n_visual_records: int = 2) -> list[dict]:
    slug = style["slug"]
    files = display_files(code_files, slug)
    dur = _declared_dur(files) or style.get("duration_catalog_sec") or (
        frames[-1]["timestamp_sec"] + 1 if frames else None)
    w = frames[0].get("width", 1920) if frames else 1920
    h = frames[0].get("height", 1080) if frames else 1080
    style_ex = _excerpt(style.get("style_md", ""), 2200)
    demo_ex = _excerpt(style.get("demo_md", ""), 2600)
    palette = (style.get("style_parsed") or {}).get("palette_hexes", [])
    treatment = (f"# {style.get('film_title') or style.get('name', slug)}\n"
                 f"Style: {style.get('name', slug)} ({slug}) · Duration: {dur}s · "
                 f"Frame: {w}x{h}\n\n## Creative treatment\n{demo_ex}\n\n"
                 f"## Style invariants\nHeadings: {'; '.join((style.get('style_parsed') or {}).get('headings', [])[:10])}\n"
                 f"Palette anchors named in STYLE.md: {', '.join(palette) or 'see STYLE.md'}\n{style_ex}")
    records = []

    # 1 — original reconstruction, text-only
    r = _base_record(style, "original_reconstruction", 1, "original_demo", commit, film_info, files, dur, w, h)
    r["prompt"] = {"user_request": (f"Make a film in the '{style.get('name', slug)}' style.\n\n"
                                    f"Brief (DEMO.md): {demo_ex}\n\nStyle specification: {style_ex}\n\n"
                                    "Return a concise treatment, shot list and timeline/audio plan, "
                                    "then the COMPLETE implementation files (stateless window.render(t))."),
                   "treatment": {"title": style.get("film_title", ""), "duration_sec": dur}}
    r["assistant"] = _format_target(treatment, files)
    records.append(r)

    # 2 — multimodal visual reconstruction (real frames -> original code)
    refs = frames_to_refs(frames) if frames else []
    windows5 = make_windows(refs, size=5, stride=5) if refs else []
    picks = []
    if windows5:
        picks = [windows5[0]]
        if len(windows5) > 1:
            picks.append(windows5[len(windows5) // 2])
    by_ts = {f["timestamp_sec"]: f for f in frames}
    # Token-budget enforcement (config max_image_tokens_per_record default 20000):
    # shrink an over-budget window instead of silently dropping images later.
    fitted = []
    for win in picks[:n_visual_records]:
        cand = win
        while len(cand.frames) > 1:
            try:
                assert_budget(cand, 20000)
                break
            except ValueError:
                cand = make_windows(cand.frames, size=max(1, len(cand.frames) // 2),
                                    stride=max(1, len(cand.frames) // 2))[0]
        fitted.append(cand)
    picks = fitted
    for i, win in enumerate(picks[:n_visual_records], start=1):
        r = _base_record(style, "multimodal_visual_reconstruction", i, "original_demo",
                         commit, film_info, files, dur, w, h)
        r["visual_inputs"] = [_frame_visual(by_ts[f.timestamp_sec]) for f in win.frames]
        r["prompt"] = {"user_request": (f"These are frames from an existing '{style.get('name', slug)}' film. "
                                        "Recreate the film: return the treatment and the complete "
                                        "stateless render(t) implementation that reproduces this "
                                        "visual sequence, preserving composition, palette, camera "
                                        "and typography."),
                       "treatment": {}}
        r["assistant"] = _format_target(treatment, files)
        records.append(r)

    # 3 — style understanding from real frames
    if frames:
        spread = [frames[0], frames[len(frames) // 2], frames[-1]]
        stats_line = ""
        if frame_stats:
            doms = [s.get("dominant_colors", []) for s in frame_stats.values()]
            stats_line = f"\nMeasured frame statistics (sampled): dominant colors {doms[:2]}; "
        r = _base_record(style, "style_understanding", 1, "original_demo", commit, film_info, [], dur, w, h)
        r["visual_inputs"] = [_frame_visual(f) for f in spread]
        r["prompt"] = {"user_request": (f"Explain the visual identity of this '{style.get('name', slug)}' "
                                        "style from these frames: composition, palette, lighting, "
                                        "typography, camera grammar, motion character, and what must "
                                        "never change for the style to remain itself."),
                       "treatment": {}}
        r["assistant"] = (
            f"# Style identity: {style.get('name', slug)} ({slug})\n\n"
            f"## Invariants (from STYLE.md)\n{style_ex}\n\n"
            f"## Palette anchors\n{', '.join(palette) or 'named in STYLE.md'}{stats_line}\n"
            "## Reading the frames\nComposition, camera and typography in the supplied frames follow the "
            "invariants above: the recurring framing, palette and type treatment are visible at "
            f"t={spread[0]['timestamp_sec']:.0f}s, t={spread[1]['timestamp_sec']:.0f}s and "
            f"t={spread[-1]['timestamp_sec']:.0f}s. Sparse 1 FPS stills cannot prove exact "
            "intermediate motion; motion claims are limited to what STYLE.md specifies.")
        records.append(r)

    # 3b — second visual-understanding record (different frame spread) + style recognition
    if frames and len(frames) >= 4:
        spread2 = [frames[len(frames) // 4], frames[(3 * len(frames)) // 4]]
        r = _base_record(style, "style_understanding", 2, "original_demo", commit, film_info, [], dur, w, h)
        r["visual_inputs"] = [_frame_visual(f) for f in spread2]
        r["prompt"] = {"user_request": (f"From these two frames of the '{style.get('name', slug)}' style, "
                                        "describe only what is visually verifiable in them: dominant "
                                        "palette, light behaviour, line/texture character, framing and "
                                        "typography. Separate observation from STYLE.md knowledge."),
                       "treatment": {}}
        r["assistant"] = (
            f"# Visual reading: {style.get('name', slug)}\n\n"
            f"Frames at t={spread2[0]['timestamp_sec']:.0f}s and t={spread2[1]['timestamp_sec']:.0f}s.\n\n"
            f"Verifiable in-frame: palette anchors {', '.join(palette) or 'per STYLE.md'}; the framing, "
            "lighting and texture follow the invariants in STYLE.md:\n" + style_ex[:1800])
        records.append(r)
        # Task E — style recognition: identify the style from frames alone.
        r = _base_record(style, "style_recognition", 1, "original_demo", commit, film_info, [], dur, w, h)
        r["visual_inputs"] = [_frame_visual(spread[0]), _frame_visual(spread[1])]
        r["prompt"] = {"user_request": ("These frames come from exactly one of the 99 Lemo-Opuscar styles. "
                                        "Identify the style: give its name and slug, then list the visual "
                                        "invariants in these frames that distinguish it from other styles "
                                        "(palette logic, camera grammar, typography, texture/motion character)."),
                       "treatment": {}}
        r["assistant"] = (
            f"# Identification: {style.get('name', slug)} (`{slug}`)\n\n"
            f"Distinguishing invariants visible in the frames and codified in STYLE.md:\n{style_ex[:2200]}\n\n"
            f"Palette anchors: {', '.join(palette) or 'see STYLE.md'}. "
            "A different style could share a subject; it could not share this combination of "
            "palette logic, camera grammar, typography and texture.")
        records.append(r)

    # 4 — timeline understanding from ordered 1 FPS frames (evenly spaced,
    # always including the LAST frame — the old [::step][:10] dropped the tail)
    if frames:
        n = min(10, len(frames))
        idxs = sorted({round(i * (len(frames) - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
        seq = [frames[i] for i in idxs]
        r = _base_record(style, "timeline_understanding", 1, "original_demo", commit, film_info, [], dur, w, h)
        r["visual_inputs"] = [_frame_visual(f) for f in seq]
        r["prompt"] = {"user_request": ("These frames are sampled at 1 FPS in chronological order from one film in the "
                                        f"'{style.get('name', slug)}' style. Describe the shot sequence and "
                                        "progression: scenes, transitions, camera movement and visual events. "
                                        "Do not invent exact intermediate motion that stills cannot show."),
                       "treatment": {}}
        cp = ""
        if change_points:
            cp = ("\nLargest frame-to-frame changes (1 FPS pixel-diff peaks, candidate cuts/events): "
                  + ", ".join(f"{c['timestamp_sec']:.0f}s (Δ{c['mean_abs_change']})" for c in change_points[:6]) + "\n")
        r["assistant"] = (f"# Timeline: {style.get('film_title') or slug}\n{cp}\n"
                          f"## Shot structure (DEMO.md)\n{_excerpt(style.get('demo_md',''), 3000)}\n\n"
                          "## Frame-by-frame progression\n" +
                          "\n".join(f"- t={f['timestamp_sec']:.0f}s: frame {f.get('frame_id','')}"
                                    for f in seq))
        records.append(r)

    # 5 — code understanding (grounded in the actual files)
    joined = "\n".join(f["content"] for f in files)
    contract_lines = [ln.strip()[:140] for ln in joined.splitlines()
                      if re.search(r"window\.(DUR|render|READY|EV)\b", ln)][:8]
    tl_keys = []
    for f in files:
        if f["path"].endswith("timeline.json"):
            try:
                tl_keys = list(json.loads(f["content"]).keys())[:10]
            except Exception:
                pass
    r = _base_record(style, "code_understanding", 1, "original_demo", commit, film_info, [], dur, w, h)
    r["prompt"] = {"user_request": (f"Here is a complete film implementation in the '{style.get('name', slug)}' style "
                                    f"({len(files)} text files). Explain how it works: the render(t) contract, "
                                    "timeline/audio wiring, determinism, and where you would change the "
                                    "subject matter without breaking the style."),
                   "treatment": {}}
    r["assistant"] = (
        f"# Implementation anatomy ({slug})\n\n"
        f"- Files: {', '.join(f['path'] for f in files[:14])}\n"
        f"- Declared duration: {dur}s\n"
        f"- Contract lines found:\n  " + "\n  ".join(contract_lines or ["(assigned indirectly — see main/film module)"]) +
        f"\n- Timeline JSON top-level keys: {tl_keys or 'no timeline.json'}\n"
        "- Determinism: every frame is drawn from absolute t alone; timeline/events files drive "
        "music, foley and subtitles so picture and sound stay frame-aligned. To retitle or "
        "re-palette the film, change the title/palette constants and timeline text — not the "
        "camera, composition or motion grammar, which carry the style.")
    records.append(r)

    # 6 — style transfer to a wholly new subject (original refs, NEW output)
    if frames and new_subject:
        dom = find_dominant_hex(files)
        new_files, desc = mutate_project(
            files, new_title=new_subject,
            palette_from=dom, palette_to=shift_hex(dom, seed) if dom else None, seed=seed)
        r = _base_record(style, "style_transfer_new_subject", 1,
                         "original_demo_derived_new_subject", commit, film_info, new_files, dur, w, h)
        r["visual_inputs"] = [_frame_visual(frames[0])]
        r["prompt"] = {"user_request": (
            f"Using the '{style.get('name', slug)}' style shown in the reference frame and its STYLE.md "
            f"invariants, make an entirely NEW film: '{new_subject}'. Preserve the style's visual "
            "grammar (palette logic, camera, typography, motion) — change the subject, story and "
            "on-screen text. Return treatment + complete stateless render(t) implementation."),
            "treatment": {"new_subject": new_subject, "mutation": desc}}
        r["assistant"] = _format_target(
            f"# {new_subject}\nA new film in the {style.get('name', slug)} style ({slug}).\n"
            f"Style invariants preserved from STYLE.md: {style_ex[:1500]}", new_files)
        records.append(r)
    return records


def to_hf_messages(record: dict, base_dir: str | None = None) -> list[dict]:
    """HF chat messages with REAL image parts for Qwen4VLProcessor:
    {'type':'image','image':<path>} entries interleaved with text."""
    user = record["prompt"]["user_request"]
    parts: list[dict] = [{"type": "text", "text": user}]
    for v in record.get("visual_inputs", []):
        path = v["image_path"]
        if base_dir:
            path = f"{base_dir.rstrip('/')}/{path}"
        if record["task_type"] == "timeline_understanding":
            parts.append({"type": "text", "text": f"[frame at {v['timestamp_sec']:.0f}s]"})
        parts.append({"type": "image", "image": path})
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": parts},
        {"role": "assistant", "content": record.get("assistant", "")},
    ]
