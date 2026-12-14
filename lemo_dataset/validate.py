"""Validation tiers, reported honestly:
L0 static contract (always), L1 browser render + determinism, L2
source-vs-original-video frame comparison (MSE).
L1 prefers the ACTUAL Lemo-Opuscar pipeline (`core/render/still.mjs`,
playwright-core, repo served at root so `/core/...` absolute imports resolve,
per-demo `tools/fonts.sh` run first — several demos await fonts that are not
in git). Falls back to a python-playwright renderer. A tier that did not run
is 'skipped'/'failed' with a reason, never faked.
Determinism compares DECODED PIXEL hashes (JPEG container bytes may vary)."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def static_contract_check(code_files: list[dict]) -> dict:
    joined = "\n".join(f.get("content") or "" for f in code_files)
    has_dur = bool(re.search(r"(window\.)?DUR\s*[:=]\s*[0-9]", joined))
    has_render = bool(re.search(r"(window\.)?render\s*[:=]", joined))
    has_ready = bool(re.search(r"(window\.)?READY\s*=\s*true", joined))
    nondet = [pat for pat in ("Math.random(", "Date.now(", "performance.now(") if pat in joined]
    dur_m = re.search(r"(?:window\.)?DUR\s*[:=]\s*([0-9]*\.?[0-9]+)", joined)
    return {
        "tier": "L0_static",
        "render_contract_ok": bool(has_dur and has_render and has_ready),
        "has_dur": has_dur, "has_render": has_render, "has_ready": has_ready,
        "declared_duration": float(dur_m.group(1)) if dur_m else None,
        "deterministic_static": not nondet,
        "nondeterministic_calls": nondet,
        "errors": ([] if (has_dur and has_render and has_ready) else
                   [f"missing contract pieces: DUR={has_dur} render={has_render} READY={has_ready}"]),
    }


def pixel_hash(path: str | Path) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return hashlib.sha256(im.tobytes()).hexdigest()


def compare_frames(a_path: str | Path, b_path: str | Path) -> dict:
    """L2: MSE between a re-rendered still and the original video's frame at
    the same timestamp (both resized to a common 320x180)."""
    import numpy as np
    from PIL import Image
    a = Image.open(a_path).convert("RGB").resize((320, 180))
    b = Image.open(b_path).convert("RGB").resize((320, 180))
    mse = float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))
    return {"tier": "L2_source_vs_render", "mse_320x180": round(mse, 3),
            "psnr_approx_db": round(10 * np.log10(255 ** 2 / mse), 2) if mse > 0 else 99.0}


def _run(cmd, cwd=None, env=None, timeout=300):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, env=env, timeout=timeout)


def _ensure_upstream_deps(repo: Path) -> str | None:
    if (repo / "node_modules" / "playwright-core").exists():
        return None
    try:
        r = _run(["npm", "ci", "--ignore-scripts"], cwd=str(repo), timeout=600)
        return None if r.returncode == 0 else (r.stderr or r.stdout)[-800:]
    except Exception as e:  # noqa: BLE001
        return str(e)[:800]


def _ensure_hdri(repo: Path) -> str | None:
    """3D demos fetch Poly Haven HDRIs from /core/assets/polyhaven (not in git).
    Upstream: `sh tools/fetch.sh hdri` (assets release pack, resumable)."""
    d = repo / "core" / "assets" / "polyhaven"
    if d.exists() and any(d.glob("*.hdr")):
        return None
    fetch = repo / "tools" / "fetch.sh"
    if not fetch.exists():
        return None
    try:
        r = _run(["sh", str(fetch), "hdri"], cwd=str(repo), timeout=900)
        return None if r.returncode == 0 else (r.stderr or r.stdout)[-800:]
    except Exception as e:  # noqa: BLE001
        return str(e)[:800]


def _ensure_demo_assets(demo: Path) -> str | None:
    """Some demos generate a texture asset in build.sh (e.g. watercolor's
    paper.py -> paper.jpg, gitignored). Run that generator if present."""
    gen = demo / "paper.py"
    if gen.exists() and not (demo / "paper.jpg").exists():
        import sys
        try:
            r = _run([sys.executable, str(gen)], cwd=str(demo), timeout=300)
            return None if r.returncode == 0 else (r.stderr or r.stdout)[-800:]
        except Exception as e:  # noqa: BLE001
            return str(e)[:800]
    return None


def _ensure_fonts(demo: Path) -> str | None:
    """Run the demo's OWN font-fetch step (patterns verified across the
    library's build.sh files): tools/fonts.sh, fetch_fonts.mjs,
    tools/fetch_fonts.py, tools/fonts.py. Always cwd=demo (several scripts
    use relative paths; running from repo root broke two demos)."""
    import sys
    errs = []
    fonts_sh = demo / "tools" / "fonts.sh"
    if fonts_sh.exists():
        try:
            r = _run(["sh", str(fonts_sh)], cwd=str(demo), timeout=300)
            if r.returncode != 0:
                errs.append((r.stderr or r.stdout)[-300:])
        except Exception as e:  # noqa: BLE001
            errs.append(str(e)[:300])
    ff = demo / "fetch_fonts.mjs"
    if ff.exists() and not (demo / "fonts" / "f0.woff2").exists():
        node = shutil.which("node")
        if node:
            try:
                r = _run([node, str(ff)], cwd=str(demo), timeout=600)
                if r.returncode != 0:
                    errs.append((r.stderr or r.stdout)[-300:])
            except Exception as e:  # noqa: BLE001
                errs.append(str(e)[:300])
    for cand in ["tools/fetch_fonts.py", "tools/fonts.py"]:
        p = demo / cand
        if p.exists():
            # Only when fonts look missing (build.sh guards similarly): the
            # fonts/ dir holds only css/license files.
            fdir = demo / "fonts"
            have = [x for x in fdir.iterdir() if x.suffix.lower() in (".ttf", ".woff2", ".otf")] if fdir.exists() else []
            if not have:
                try:
                    r = _run([sys.executable, str(p)], cwd=str(demo), timeout=600)
                    if r.returncode != 0:
                        errs.append((r.stderr or r.stdout)[-300:])
                except Exception as e:  # noqa: BLE001
                    errs.append(str(e)[:300])
            break
    fonts_ok = (demo / "fonts").exists() and any(
        x.suffix.lower() in (".ttf", ".woff2", ".otf") for x in (demo / "fonts").iterdir())
    if errs and not fonts_ok:
        return "; ".join(errs)[:800]
    return None


def _upstream_stills_loop(repo: Path, slug: str, times, original_frames_dir=None) -> dict | None:
    node = shutil.which("node")
    still = repo / "core" / "render" / "still.mjs"
    if not node or not still.exists():
        return None
    demo = repo / "styles" / slug / "demo"
    err = _ensure_upstream_deps(repo)
    if err:
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                "reason": f"npm ci failed: {err}"}
    err = _ensure_fonts(demo)
    if err:
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                "reason": f"fonts.sh failed: {err}"}
    err = _ensure_demo_assets(demo) or _ensure_hdri(repo)
    if err:
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                "reason": f"asset fetch failed: {err}"}
    env = dict(os.environ)
    chrome = env.get("PLAYWRIGHT_CHROME") or shutil.which("chromium") or shutil.which("google-chrome")
    if chrome:
        env["PLAYWRIGHT_CHROME"] = chrome
    hashes, stills = [], []
    try:
        for t in times:
            with tempfile.TemporaryDirectory(prefix=f"lemo-det-{slug}-") as td:
                r = _run([node, str(still), str(demo), str(t), "--out", td, "--prefix", "det_"],
                         cwd=str(repo), env=env, timeout=600)
                f = Path(td) / f"det_{t}.jpg"
                if r.returncode != 0 or not f.exists():
                    return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                            "reason": f"still.mjs t={t} exit={r.returncode}: {(r.stderr or r.stdout)[-800:]}"}
                hashes.append(pixel_hash(f))
                stills.append({"t": t, "pixel_sha256": hashes[-1]})
                if original_frames_dir:
                    ofd = Path(original_frames_dir)
                    cand = sorted(ofd.glob("frame_*.jpg"))
                    if cand:
                        idx = min(max(int(round(t)), 0), len(cand) - 1)
                        stills[-1]["source_compare"] = compare_frames(f, cand[idx])
                        stills[-1]["source_frame"] = cand[idx].name
    except Exception as e:  # noqa: BLE001
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                "reason": str(e)[:800]}
    deterministic = (hashes[0] == hashes[-1]) if len(times) >= 3 and times[0] == times[-1] else None
    return {"tier": "L1_browser", "status": "ran", "method": "upstream_still_mjs",
            "deterministic": deterministic, "stills": stills}


def _upstream_determinism(repo: Path, slug: str, times, original_frames_dir=None) -> dict | None:
    """Primary L1: ONE browser session, render(t) sequence (5,2,5) via
    upstream page.mjs — the spec's statelessness test. Falls back to the
    per-t still.mjs loop if the session script fails."""
    node = shutil.which("node")
    script = Path(__file__).with_name("determinism_check.mjs")
    if not node or not script.exists():
        return _upstream_stills_loop(repo, slug, times, original_frames_dir)
    demo = repo / "styles" / slug / "demo"
    err = _ensure_upstream_deps(repo)
    if err:
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                "reason": f"npm ci failed: {err}"}
    err = _ensure_fonts(demo)
    if err:
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                "reason": f"fonts.sh failed: {err}"}
    err = _ensure_demo_assets(demo) or _ensure_hdri(repo)
    if err:
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_still_mjs",
                "reason": f"asset fetch failed: {err}"}
    env = dict(os.environ)
    chrome = env.get("PLAYWRIGHT_CHROME") or shutil.which("chromium") or shutil.which("google-chrome")
    if chrome:
        env["PLAYWRIGHT_CHROME"] = chrome
    times_str = ",".join(str(float(t)) for t in times)
    try:
        with tempfile.TemporaryDirectory(prefix=f"lemo-det-{slug}-") as td:
            r = _run([node, str(script), str(repo), slug, td, times_str],
                     cwd=str(repo), env=env, timeout=900)
            files = [Path(td) / f"seq_{i}.jpg" for i in range(len(times))]
            if r.returncode != 0 or not all(f.exists() for f in files):
                fb = _upstream_stills_loop(repo, slug, times, original_frames_dir)
                if fb is not None:
                    fb["session_attempt_error"] = (r.stderr or r.stdout)[-400:]
                    return fb
                return {"tier": "L1_browser", "status": "failed", "method": "upstream_session",
                        "reason": f"determinism_check exit={r.returncode}: {(r.stderr or r.stdout)[-800:]}"}
            hashes = [pixel_hash(f) for f in files]
            stills = []
            for i, t in enumerate(times):
                rec = {"t": float(t), "pixel_sha256": hashes[i]}
                if original_frames_dir and i == 0:
                    cand = sorted(Path(original_frames_dir).glob("frame_*.jpg"))
                    if cand:
                        idx = min(max(int(round(float(t))), 0), len(cand) - 1)
                        rec["source_compare"] = compare_frames(files[i], cand[idx])
                        rec["source_frame"] = cand[idx].name
                stills.append(rec)
            deterministic = (hashes[0] == hashes[-1]) if len(times) >= 3 and float(times[0]) == float(times[-1]) else None
            return {"tier": "L1_browser", "status": "ran", "method": "upstream_one_session",
                    "deterministic": deterministic, "stills": stills}
    except Exception as e:  # noqa: BLE001
        return {"tier": "L1_browser", "status": "failed", "method": "upstream_one_session",
                "reason": str(e)[:800]}


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def _playwright_fallback(repo: Path, slug: str, times, timeout_sec: int) -> dict:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        return {"tier": "L1_browser", "status": "skipped", "method": "python_playwright",
                "reason": f"playwright unavailable and upstream still.mjs unavailable: {e}"}
    handler = lambda *a, **kw: _QuietHandler(*a, directory=str(repo), **kw)  # noqa: E731
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors: list[str] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--use-gl=angle", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 960, "height": 540})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{port}/styles/{slug}/demo/index.html", timeout=timeout_sec * 1000)
            page.wait_for_function("window.READY === true", timeout=timeout_sec * 1000)
            dur = page.evaluate("window.DUR")
            hashes = []
            for t in times:
                page.evaluate(f"window.render && window.render({t})")
                page.wait_for_timeout(120)
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                    tf.write(page.screenshot(type="jpeg", quality=90))
                    hashes.append(pixel_hash(tf.name))
            browser.close()
        deterministic = (hashes[0] == hashes[-1]) if len(times) >= 3 and times[0] == times[-1] else None
        return {"tier": "L1_browser", "status": "ran", "method": "python_playwright",
                "declared_duration": dur, "deterministic": deterministic,
                "pixel_hashes": hashes, "page_errors": errors[:10]}
    except Exception as e:  # noqa: BLE001
        return {"tier": "L1_browser", "status": "failed", "method": "python_playwright",
                "reason": str(e)[:500], "page_errors": errors[:10]}
    finally:
        server.shutdown()


def browser_determinism(repo: str | Path, slug: str, times=(5.0, 2.0, 5.0),
                        timeout_sec: int = 45, original_frames_dir: str | Path | None = None) -> dict:
    repo = Path(repo).resolve()
    demo_dir = repo / "styles" / slug / "demo"
    if not (demo_dir / "index.html").exists():
        return {"tier": "L1_browser", "status": "skipped", "reason": f"no demo/index.html for {slug}"}
    up = _upstream_determinism(repo, slug, times, original_frames_dir)
    if up is not None:
        return up
    return _playwright_fallback(repo, slug, times, timeout_sec)
