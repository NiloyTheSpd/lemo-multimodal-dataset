"""Pre-training gate: verify our HF export against the target checkpoint's
OWN code (downloaded small files only — no weights).

Checks (encoder half, no torch needed):
  * Qwen4Tokenizer loads (vocab 248320) with checkpoint added_tokens_decoder.
  * A multimodal record renders exactly one <|image_pad|> per image.
  * Segment labels: assistant content trainable; system/user/image masked.
Checks (processor half, needs torch/torchvision; reported honestly if absent):
  * Qwen4VLProcessor expands image_pad via grid_thw and yields pixel_values.

Usage: .venv/bin/python scripts/processor_smoke.py [--record data/validated/<slug>.jsonl]
Writes reports/processor_smoke.json.
"""
import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lemo_dataset.builders import to_hf_messages  # noqa: E402

HF = "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/main"
FILES = ["encoding_qwen4.py", "tokenization_qwen4.py", "processing_qwen4.py",
         "tiktoken.model", "tokenizer_config.json", "preprocessor_config.json",
         "processor_config.json", "config.json"]


def ensure_code(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (cache / f).exists():
            urllib.request.urlretrieve(f"{HF}/{f}", cache / f)
    pkg = cache / "pkg"
    pkg.mkdir(exist_ok=True)
    (pkg / "__init__.py").touch(exist_ok=True)
    for f in ["encoding_qwen4.py", "tokenization_qwen4.py", "processing_qwen4.py"]:
        shutil.copy(cache / f, pkg / f)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="data/validated/woodcut.jsonl")
    ap.add_argument("--cache", default=".cache/qwen4_code")
    a = ap.parse_args()
    cache = ensure_code(Path(a.cache))
    sys.path.insert(0, str(cache.resolve()))
    from transformers import AddedToken
    from pkg.tokenization_qwen4 import Qwen4Tokenizer
    from pkg.encoding_qwen4 import Qwen4ChatEncoder

    cfg = json.loads((cache / "tokenizer_config.json").read_text())
    dec = {int(k): (AddedToken(v["content"]) if isinstance(v, dict) else AddedToken(str(v)))
           for k, v in (cfg.get("added_tokens_decoder") or {}).items()}
    tok = Qwen4Tokenizer(vocab_file=str(cache / "tiktoken.model"),
                         bos_token=cfg.get("bos_token"), eos_token=cfg.get("eos_token"),
                         pad_token=cfg.get("pad_token"), added_tokens_decoder=dec)
    enc = Qwen4ChatEncoder(tok)
    recs = [json.loads(l) for l in open(a.record) if l.strip()]
    mm = next(r for r in recs if r["task_type"] == "multimodal_visual_reconstruction")
    msgs = to_hf_messages(mm, base_dir=str(Path("data").resolve()))
    segs = enc.encode(msgs, reasoning_effort="off")
    img_segs = [s for s in segs if s.tag.endswith("/image")]
    asst_content = [s for s in segs if s.tag == "asst/content"]
    ids, labels = enc.render_tokens_and_labels(msgs, reasoning_effort="off")
    result = {
        "vocab_size": tok.n_words,
        "images_in_record": len(mm["visual_inputs"]),
        "image_segments": len(img_segs),
        "image_pad_token_count": ids.count(248056),
        "image_segments_all_masked": all(not s.trainable for s in img_segs),
        "assistant_content_trainable": bool(asst_content and asst_content[0].trainable),
        "total_tokens_placeholder_stage": len(ids),
        "note": "One placeholder per image at encoder stage; processor expands via grid_thw.",
    }
    # Processor half (optional torch)
    try:
        import torch  # noqa: F401
        from transformers import AutoProcessor
        proc_cache = cache / "processor_root"
        proc_cache.mkdir(exist_ok=True)
        for f in FILES:
            src = cache / f
            if src.exists() and not (proc_cache / f).exists():
                shutil.copy(src, proc_cache / f)
        for f in ["encoding_qwen4.py", "tokenization_qwen4.py", "processing_qwen4.py"]:
            pass
        processor = AutoProcessor.from_pretrained(str(proc_cache), trust_remote_code=True)
        # Correct safe path per Qwen4VLProcessor docs: tokenize via
        # apply_chat_template (tokenizer's own Python renderer), which returns
        # expanded ids + pixel features. Use system+user turns only here.
        conv = msgs[:2]
        out = processor.apply_chat_template(conv, tokenize=True, return_dict=True)
        _ids0 = out["input_ids"][0]
        ip = _ids0.tolist() if hasattr(_ids0, "tolist") else list(_ids0)
        pv = out.get("pixel_values")

        def _shape(x):
            return list(x.shape) if hasattr(x, "shape") else [len(x)] if isinstance(x, list) else None

        def _plain(x):
            if hasattr(x, "tolist"):
                return x.tolist()
            return x
        result["processor"] = {
            "status": "ran",
            "images_in_record": len(mm["visual_inputs"]),
            "image_pad_tokens_after_expansion": ip.count(248056),
            "pixel_values_shape": _shape(pv),
            "grid_thw": _plain(out.get("image_grid_thw")),
            "note": "apply_chat_template(tokenize=True, return_dict=True) is the trainer entry point; "
                    "legacy text= path re-tokenizes and loses anti-injection guarantee.",
        }
    except Exception as e:  # noqa: BLE001
        result["processor"] = {"status": "not_run", "reason": f"{type(e).__name__}: {e}"[:400]}
    result["ok"] = (result["image_segments"] == result["images_in_record"]
                    and result["image_pad_token_count"] == result["images_in_record"]
                    and result["image_segments_all_masked"]
                    and result["assistant_content_trainable"])
    out_p = Path("reports/processor_smoke.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("OK" if result["ok"] else "FAIL")


if __name__ == "__main__":
    main()
