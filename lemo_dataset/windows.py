"""Frame windowing + image-token accounting for the Qwen4 vision processor.

Token estimate mirrors processing_qwen4.py: patch 16, spatial merge 2, so a
still image contributes ceil(w/16)*ceil(h/16)/4 image_pad tokens (temporal
patch 2 applies to video inputs; our frames are stills).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class FrameRef:
    timestamp_sec: float
    image_path: str
    width: int
    height: int
    frame_id: str = ""


@dataclass
class Window:
    window_id: str
    frames: list


def image_tokens(width: int, height: int, patch: int = 16, merge: int = 2) -> int:
    return math.ceil(width / patch) * math.ceil(height / patch) // (merge * merge)


def window_image_tokens(window: Window) -> int:
    return sum(image_tokens(f.width, f.height) for f in window.frames)


def make_windows(frames: list, size: int, stride: int | None = None, prefix: str = "window") -> list[Window]:
    """Chronological windows; stride defaults to size (no overlap). Sizes
    1/3/5/10 are the supported training groupings; the full frame set is
    always preserved on disk regardless of grouping."""
    if size <= 0:
        raise ValueError("window size must be positive")
    stride = stride or size
    ordered = sorted(frames, key=lambda f: f.timestamp_sec)
    out: list[Window] = []
    i = 0
    while i < len(ordered):
        chunk = ordered[i:i + size]
        out.append(Window(window_id=f"{prefix}_{len(out)+1:04d}", frames=list(chunk)))
        i += stride
    return out


def assert_budget(window: Window, max_image_tokens: int) -> int:
    tokens = window_image_tokens(window)
    if tokens > max_image_tokens:
        raise ValueError(
            f"window {window.window_id}: {tokens} image tokens exceeds budget {max_image_tokens}")
    return tokens


def frames_to_refs(frame_dicts: list[dict]) -> list[FrameRef]:
    # Prefer TRAINING-derivative dimensions for token accounting when present
    # (the processor sees the derivative, not the 1080p original).
    return [FrameRef(timestamp_sec=float(f["timestamp_sec"]), image_path=f["image_path"],
                      width=int(f.get("train_width", f["width"])),
                      height=int(f.get("train_height", f["height"])),
                      frame_id=f.get("frame_id", "")) for f in frame_dicts]
