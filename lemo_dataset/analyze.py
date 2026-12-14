"""Visual/timeline analysis of extracted frames (real pixel statistics via
Pillow+numpy; no invented descriptions). Sparse 1 FPS frames support
composition/palette/change claims only — never exact intermediate motion."""
from __future__ import annotations

import numpy as np
from pathlib import Path


def frame_stats(path: str | Path) -> dict:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    small = im.resize((64, 64))
    arr = np.asarray(small, dtype=np.float64) / 255.0
    q = im.quantize(colors=6)
    palette = q.getpalette() or []
    counts = sorted(q.getcolors() or [], key=lambda c: -c[0])[:4]
    top = []
    for count, idx in counts:
        rgb = palette[idx * 3:idx * 3 + 3]
        if len(rgb) == 3:
            top.append({"#%02X%02X%02X" % tuple(rgb): round(count / (im.width * im.height), 3)})
    return {
        "mean_rgb": [round(float(x), 4) for x in arr.reshape(-1, 3).mean(axis=0)],
        "brightness": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "dominant_colors": top,
    }


def _thumb_array(path: str | Path) -> np.ndarray:
    from PIL import Image
    im = Image.open(path).convert("L").resize((64, 36))
    return np.asarray(im, dtype=np.float64) / 255.0


def timeline_changes(frames: list[dict]) -> list[dict]:
    """Per-second mean-absolute pixel change between consecutive 1 FPS frames;
    peaks mark likely cuts/events (reported as candidates, not certainties)."""
    out = []
    prev = None
    for f in frames:
        arr = _thumb_array(f["abs_path"] if "abs_path" in f else f["image_path"])
        if prev is not None:
            out.append({"timestamp_sec": f["timestamp_sec"],
                        "mean_abs_change": round(float(np.abs(arr - prev).mean()), 4)})
        prev = arr
    return out


def biggest_changes(frames: list[dict], n: int = 5) -> list[dict]:
    ch = timeline_changes(frames)
    return sorted(ch, key=lambda c: -c["mean_abs_change"])[:n]
