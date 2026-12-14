import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from gguf_inspect import GGUFHeader  # noqa: E402
from tensor_inventory import inventory  # noqa: E402
from freeze import partition_params  # noqa: E402
from unsloth_probe import check_source  # noqa: E402


def _gguf_bytes() -> bytes:
    def s(x: bytes) -> bytes:
        return struct.pack("<Q", len(x)) + x
    out = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    out += s(b"general.architecture") + struct.pack("<I", 8) + s(b"qwen4exp")
    out += s(b"general.file_type") + struct.pack("<I", 4) + struct.pack("<I", 7)
    out += s(b"per_layer_token_embd.weight") + struct.pack("<I", 2)
    out += struct.pack("<QQ", 128, 160003584) + struct.pack("<I", 8) + struct.pack("<Q", 0)
    return out


def test_gguf_parser_finds_engram():
    h = GGUFHeader(_gguf_bytes())
    s = h.summary()
    assert s["architecture"] == "qwen4exp" and s["has_engram"]
    assert s["ple_tensors"][0]["dims"] == [128, 160003584]
    assert s["ple_tensors"][0]["type"] == "Q8_0"
    assert s["file_type"] == "MOSTLY_Q8_0"


def test_inventory_engram_math():
    idx = {"metadata": {"total_size": 113646523896.0}, "weight_map": {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "m-00001.safetensors",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "m-00001.safetensors",
        "model.visual.merger.linear_fc1.weight": "m-00033.safetensors",
        "model.language_model.embed_tokens.weight": "m-00033.safetensors",
    }}
    def hdr(shard):
        return {
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": {"dtype": "BF16", "shape": [1250028, 128]},
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": {"dtype": "BF16", "shape": [1250028, 128]},
            "model.visual.merger.linear_fc1.weight": {"dtype": "BF16", "shape": [2048, 8192]},
            "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [248320, 2048]},
        }
    inv = inventory(idx, hdr)
    assert inv["engram"]["shard_tensors"] == 2
    assert inv["engram"]["elements"] == 2 * 1250028 * 128
    assert inv["vision_merger_tensors"] == 1


def test_freeze_partition():
    names = [
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.merger.linear_fc1.weight",
        "model.language_model.layers.5.self_attn.q_proj.weight",
        "mtp.head.weight",
    ]
    p = partition_params(names, freeze_vision=True, train_merger=False)
    assert len(p["engram"]) == 1 and p["engram"][0] in p["frozen"]
    assert "model.visual.blocks.0.attn.qkv.weight" in p["frozen"]
    assert "model.visual.merger.linear_fc1.weight" in p["frozen"]
    assert "model.language_model.layers.5.self_attn.q_proj.weight" in p["trainable"]
    p2 = partition_params(names, freeze_vision=True, train_merger=True)
    assert "model.visual.merger.linear_fc1.weight" in p2["trainable"]


def test_unsloth_check_source_synthetic():
    texts = {
        "models/gguf_packed_archs.py": '"qwen4exp": _qwen4exp, FrozenTableStore per_layer_token_embd',
        "models/vision.py": '"qwen4_moe", tokenizer-compat',
        "save.py": "mmproj qwen4_moe",
    }
    c = check_source(texts)
    assert all(c.values())


def test_checkpoint_diff_detects_merger_change(tmp_path):
    import torch
    from safetensors.torch import save_file
    from checkpoint_diff import compare
    def mk(name, mv):
        d = tmp_path / name; d.mkdir()
        save_file({
            "model.visual.merger.linear_fc1.weight": torch.full((2, 2), mv),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.full((3,), 7.0),
        }, str(d / "model.safetensors"), metadata={"format": "pt"})
        return d
    same = compare(mk("b", 1.0), mk("m", 1.0))
    assert same["merger_unchanged"] and same["engram_intact"]
    diff = compare(mk("b2", 1.0), mk("m2", 2.0))
    assert not diff["merger_unchanged"]
    assert diff["groups"]["engram"]["changed"] == []


def test_quant_bpw_table():
    from quant_types import bpw_of, candidate_table
    assert bpw_of("IQ1_S") == pytest.approx(1.56, abs=0.05)   # not literal 1-bit
    assert bpw_of("Q8_0") == pytest.approx(8.5, abs=0.1)
    assert bpw_of("Q1_0") == pytest.approx(1.125, abs=0.05)
    names = [r["quant"] for r in candidate_table()]
    for q in ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_NL", "IQ3_XXS", "IQ2_XXS", "IQ1_S", "TQ1_0", "Q1_0"]:
        assert q in names


def test_ensure_fonts_no_crash_on_missing(tmp_path):
    # Regression: precedence bug in the return expression crashed 13 styles.
    from lemo_dataset.validate import _ensure_fonts
    demo = tmp_path / "demo"; demo.mkdir()
    assert _ensure_fonts(demo) is None  # no scripts, no fonts dir
    (demo / "tools").mkdir(); (demo / "fonts").mkdir()
    (demo / "tools" / "fonts.py").write_text("raise SystemExit(3)\n")
    out = _ensure_fonts(demo)
    assert out is None or isinstance(out, str)  # must not raise


def test_hf_sha256sums_and_verify_logic(tmp_path):
    from hf_publish import sha256_file, verify_remote
    f = tmp_path / "model-Q8_0.gguf"; f.write_bytes(b"hello world")
    sums = tmp_path / "SHA256SUMS"
    from hf_publish import write_sha256sums
    write_sha256sums(tmp_path)
    assert sha256_file(f) in sums.read_text() and "model-Q8_0.gguf" in sums.read_text()
    class S:
        def __init__(s2, rf, sha, size): s2.rfilename, s2.size = rf, size; s2.lfs = type("L", (), {"sha256": sha})()
    class Info: pass
    info = Info()
    info.siblings = [S("model-Q8_0.gguf", sha256_file(f), f.stat().st_size),
                     S("SHA256SUMS", "deadbeef", 10)]
    class Api:
        def model_info(self, repo_id, repo_type=None, blobs=False): return info
    res = verify_remote(Api(), "u/r", "model", tmp_path)
    by = {r["file"]: r["status"] for r in res["files"]}
    assert by["model-Q8_0.gguf"] == "verified"
    assert by["SHA256SUMS"] == "sha_mismatch"  # fake remote sha -> detected, not silently ok
    assert res["ok"] is False


def test_workflow_static_decision():
    from workflow_probe import static_decision
    d = static_decision({"checks": {"gguf_packed_qwen4exp": True, "vision_qwen4_moe": True}})
    assert d["A_gguf_packed_text"] and d["B_safetensors_vision"]
    assert d["A_vision_attached"] is None  # honestly unknown until in-env load test
    assert any("vision tower" in x for x in d["bf16_needed_for"])


@pytest.mark.skipif(not (Path(".cache/qwen4_code/processor_root").exists()
                         and Path("data/validated/woodcut.jsonl").exists()
                         and Path("data/training_images/woodcut/frame_000001.jpg").exists()),
                  reason="processor cache or pilot data not present")
def test_collator_alignment_real_processor():
    import torch  # noqa: F401
    from transformers import AutoProcessor, AddedToken
    from training.collator import Qwen4Collator, IMAGE_PAD_ID
    cache = Path(".cache/qwen4_code")
    sys.path.insert(0, str(cache.resolve()))
    from pkg.tokenization_qwen4 import Qwen4Tokenizer
    from pkg.encoding_qwen4 import Qwen4ChatEncoder
    cfg = json.loads((cache / "tokenizer_config.json").read_text())
    dec = {int(k): (AddedToken(v["content"]) if isinstance(v, dict) else AddedToken(str(v)))
           for k, v in (cfg.get("added_tokens_decoder") or {}).items()}
    tok = Qwen4Tokenizer(vocab_file=str(cache / "tiktoken.model"), bos_token=cfg.get("bos_token"),
                         eos_token=cfg.get("eos_token"), pad_token=cfg.get("pad_token"),
                         added_tokens_decoder=dec)
    enc = Qwen4ChatEncoder(tok)
    proc = AutoProcessor.from_pretrained(str(cache / "processor_root"), trust_remote_code=True)
    recs = [json.loads(l) for l in open("data/validated/woodcut.jsonl")]
    mm = next(r for r in recs if r["task_type"] == "multimodal_visual_reconstruction")
    mm = dict(mm)
    mm["assistant"] = mm["assistant"][:3000]  # test-size only; alignment logic unchanged
    col = Qwen4Collator(proc, enc, data_root="data")
    item = col.encode_record(mm)
    assert len(item["input_ids"]) == len(item["labels"])
    pads = [i for i, t in enumerate(item["input_ids"]) if t == IMAGE_PAD_ID]
    assert pads and all(item["labels"][i] == -100 for i in pads)
    trainable = [i for i, l in enumerate(item["labels"]) if l != -100]
    assert trainable and all(item["labels"][i] == item["input_ids"][i] for i in trainable)
    assert item["pixel_values"] is not None
    batch = col([mm])
    assert batch["input_ids"].shape[0] == 1
    assert batch["pixel_values"].shape[0] == sum(g[1] * g[2] for g in item["image_grid_thw"])
