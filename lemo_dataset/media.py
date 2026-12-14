"""Media handling: probe, download original films, 1 FPS frame extraction,
audio extraction, training derivatives. Originals are never modified."""
from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

from .provenance import sha256_file

UA = {"User-Agent": "lemo-multimodal-dataset/0.1 (+https://github.com/lemomo-ai/lemo-opuscar)"}


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def probe_video(path: str | Path) -> dict:
    r = _run(["ffprobe", "-v", "error", "-show_format", "-show_streams",
              "-of", "json", str(path)])
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {r.stderr.strip()}")
    d = json.loads(r.stdout)
    fmt = d.get("format", {})
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    sub = [s for s in d.get("streams", []) if s.get("codec_type") == "subtitle"]
    return {
        "duration_sec": float(fmt.get("duration") or v.get("duration") or 0.0),
        "start_time_sec": float(fmt.get("start_time") or 0.0),
        "width": int(v.get("width") or 0), "height": int(v.get("height") or 0),
        "fps": v.get("avg_frame_rate", ""),
        "video_codec": v.get("codec_name", ""),
        "has_audio": a is not None,
        "audio_codec": (a or {}).get("codec_name", ""),
        "audio_sample_rate": (a or {}).get("sample_rate", ""),
        "audio_channels": (a or {}).get("channels", ""),
        "has_subtitles": bool(sub),
        "subtitle_streams": len(sub),
        "size_bytes": Path(path).stat().st_size,
        "bitrate": fmt.get("bit_rate", ""),
    }


def expected_frame_count(duration_sec: float, fps: int = 1) -> int:
    """fps=1 filter emits a frame at t=0,1,2,...: count depends on the exact
    container end (duration may be 59.96 for a '60s' film)."""
    return int(duration_sec * fps) + 1


def frame_count_ok(duration_sec: float, count: int, tolerance_sec: float = 1.5) -> bool:
    return abs(count - duration_sec) <= tolerance_sec + 1


def download_url(url: str, dest: str | Path, retries: int = 2) -> Path:
    dest = Path(dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f, length=1 << 20)
            tmp.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001 - retry then surface
            last = e
    raise RuntimeError(f"download failed {url}: {last}")


def download_film(slug: str, dest_dir: str | Path, sources: dict,
                  expected_720p_sha256: str | None = None,
                  prefer: str = "release_1080p") -> dict:
    """Fetch the ORIGINAL film. Prefers the full-quality Releases asset;
    falls back to the 720p Pages cut, verified against films_repo.json sha256.
    Returns provenance info including which tier was actually obtained."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{slug}.mp4"
    sidecar = dest_dir / f"{slug}.film.json"
    tiers = [("release_1080p", sources["full_film_url"].format(slug=slug)),
             ("pages_720p", sources["pages_film_url"].format(slug=slug))]
    if prefer == "pages_720p":
        tiers.reverse()
    # AUDIT FIX: the old code returned an existing file labeled with whichever
    # tier was tried first, mislabeling a previous 720p download as 1080p.
    # Tier is now recorded in a sidecar at download time; without one, the
    # sha256 against films_repo.json decides (720p sha is definitive).
    if dest.exists() and dest.stat().st_size > 0:
        digest = sha256_file(dest)
        if sidecar.exists():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            return {"path": str(dest), "url": meta.get("url", ""), "tier": meta.get("tier", "unknown"),
                    "sha256": digest, "verified_sha256": bool(expected_720p_sha256 and digest == expected_720p_sha256)}
        if expected_720p_sha256 and digest == expected_720p_sha256:
            return {"path": str(dest), "url": tiers[-1][1], "tier": "pages_720p",
                    "sha256": digest, "verified_sha256": True}
        if expected_720p_sha256:
            # Not the known 720p file -> it is the full-quality download.
            return {"path": str(dest), "url": tiers[0][1], "tier": "release_1080p",
                    "sha256": digest, "verified_sha256": False}
        # Unknown provenance and no way to verify: fall through and re-download
        # the preferred tier so the label is certainly correct.
    errors = []
    for tier, url in tiers:
        try:
            download_url(url, dest)
            digest = sha256_file(dest)
            if tier == "pages_720p" and expected_720p_sha256 and digest != expected_720p_sha256:
                errors.append(f"{tier}: sha256 mismatch after download")
                dest.unlink(missing_ok=True)
                continue
            sidecar.write_text(json.dumps({"tier": tier, "url": url, "sha256": digest}, indent=2),
                               encoding="utf-8")
            return {"path": str(dest), "url": url, "tier": tier, "sha256": digest,
                    "verified_sha256": bool(expected_720p_sha256 and tier == "pages_720p")}
        except Exception as e:  # noqa: BLE001
            errors.append(f"{tier}: {e}")
    raise RuntimeError(f"all film sources failed for {slug}: {errors}")


def extract_frames_1fps(video: str | Path, out_dir: str | Path, slug: str,
                        fps: int = 1, quality: int = 2) -> list[dict]:
    """Extract EVERY frame at 1 FPS. Writes <out_dir>/<slug>/frame_%06d.jpg and
    returns timestamped metadata (timestamp = container start + index seconds,
    the fps filter's sampling grid)."""
    info = probe_video(video)
    target = Path(out_dir) / slug
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("frame_*.jpg"):
        old.unlink()
    pat = str(target / "frame_%06d.jpg")
    r = _run(["ffmpeg", "-y", "-v", "error", "-i", str(video),
              "-vf", f"fps={fps}", "-q:v", str(quality), pat])
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed for {video}: {r.stderr.strip()}")
    files = sorted(target.glob("frame_*.jpg"))
    start = info["start_time_sec"]
    frames = []
    for i, f in enumerate(files):
        frames.append({
            "frame_id": f"{slug}_{i + 1:06d}",
            "style_slug": slug,
            "demo_id": f"{slug}_demo",
            "timestamp_sec": round(start + i / fps, 3),
            "source_video": Path(video).name,
            "image_path": f"{slug}/{f.name}",
            "abs_path": str(f),
            "width": info["width"], "height": info["height"],
            "fps_sampling": fps,
            "sha256": sha256_file(f),
            "size_bytes": f.stat().st_size,
        })
    return frames


def extract_audio(video: str | Path, dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = _run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn",
              "-c:a", "pcm_s16le", "-ar", "44100", str(dest)])
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed for {video}: {r.stderr.strip()}")
    return dest


def extract_subtitles(video: str | Path, dest: str | Path) -> Path | None:
    info = probe_video(video)
    if not info["has_subtitles"]:
        return None
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = _run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-map", "0:s:0", str(dest)])
    return dest if r.returncode == 0 else None


def make_derivative(src: str | Path, dest: str | Path, max_edge: int = 1024, quality: int = 88) -> Path:
    """Training-ready resized derivative; the original frame is untouched."""
    from PIL import Image
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    w, h = im.size
    scale = min(1.0, max_edge / max(w, h)) if max(w, h) else 1.0
    if scale < 1.0:
        im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    im.save(dest, "JPEG", quality=quality)
    return dest
