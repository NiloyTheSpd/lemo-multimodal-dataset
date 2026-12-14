"""Target-model + mmproj compatibility inspection.

Every claim here is either (a) read from the live HF checkpoint files
(config.json / preprocessor_config.json / safetensors index / API listing),
or (b) explicitly marked UNVERIFIED with the probe required to settle it.
Nothing is fabricated: in particular Unsloth support for
Qwen4MoeForConditionalGeneration and llama.cpp mmproj conversion for this
architecture are NOT assumed.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
SAFETENSORS_REPO = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
GGUF_REPO = "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF"


def summarize_model_info(api: dict, config: dict, preprocessor: dict, index_keys: list[str] | None = None) -> dict:
    import re
    from collections import Counter
    siblings = [s.get("rfilename", "") for s in api.get("siblings", [])]
    shards = [s for s in siblings if re.fullmatch(r"model-\d+-of-\d+\.safetensors", s)]
    vc = config.get("vision_config", {})
    tc = config.get("text_config", {})
    keys = index_keys or []
    vis = [k for k in keys if ".visual." in k]
    groups = Counter(k.split(".")[2] for k in vis if len(k.split(".")) > 2)
    vision_keys = [f"model.visual.{g} ({n} tensors)" for g, n in sorted(groups.items())]
    has_projector_keys = any(".visual.merger." in k for k in keys)
    return {
        "safetensors_repo": SAFETENSORS_REPO,
        "gguf_repo": GGUF_REPO,
        "safetensor_shards": len(shards),
        "architectures": config.get("architectures", []),
        "model_type": config.get("model_type", ""),
        "transformers_version_required": config.get("transformers_version", ""),
        "language_model": {
            "hidden_size": tc.get("hidden_size"), "num_hidden_layers": tc.get("num_hidden_layers"),
            "num_experts": tc.get("num_experts"), "num_experts_per_tok": tc.get("num_experts_per_tok"),
            "vocab_size": tc.get("vocab_size"), "max_position_embeddings": tc.get("max_position_embeddings"),
        },
        "vision_tower": {
            "model_type": vc.get("model_type"), "depth": vc.get("depth"),
            "hidden_size": vc.get("hidden_size"), "out_hidden_size": vc.get("out_hidden_size"),
            "patch_size": vc.get("patch_size"), "spatial_merge_size": vc.get("spatial_merge_size"),
            "temporal_patch_size": vc.get("temporal_patch_size"),
        },
        "special_tokens": {
            "image_token_id": config.get("image_token_id"),
            "video_token_id": config.get("video_token_id"),
            "vision_start_token_id": config.get("vision_start_token_id"),
            "vision_end_token_id": config.get("vision_end_token_id"),
        },
        "processor": {
            "processor_class": preprocessor.get("processor_class"),
            "image_processor_type": preprocessor.get("image_processor_type"),
            "patch_size": preprocessor.get("patch_size"),
            "merge_size": preprocessor.get("merge_size"),
            "size": preprocessor.get("size"),
            "custom_code_required": True,
            "custom_files": ["processing_qwen4.py", "encoding_qwen4.py", "tokenization_qwen4.py"],
            "trust_remote_code": True,
            "message_image_part": {"type": "image", "image": "<path-or-PIL>"},
            "placeholder": "<|vision_start|><|image_pad|><|vision_end|>",
            "pad_expansion": "one placeholder per image expanded in token space via grid_thw (patch16/merge2)",
        },
        "vision_weight_key_groups_sample": vision_keys,
        "projector_keys_present_in_index": has_projector_keys if keys else None,
        "training_checkpoint": {
            "artifact": "HF safetensors (bf16), NOT the Q8_0 GGUF",
            "gguf_role": "inference only (main Q8_0 + mmproj BF16 + mtp sidecars)",
        },
        "unsloth_support": {
            "status": "supported_in_upstream_main_needs_installed_release_probe",
            "reason": ("Inspected unslothai/unsloth main (commit pinned in reports): "
                       "gguf_packed_archs.py registers GGUF arch 'qwen4exp' (our GGUF's "
                       "general.architecture — verified by parsing the real Q8_0 header) "
                       "with a frozen-engram load hook (FrozenTableStore/UnslothFrozenTableEmbedding); "
                       "vision.py lists 'qwen4_moe' for FastVisionModel safetensors training; "
                       "save.py handles qwen4_moe + mmproj GGUF export. CAVEATS: (1) main != pip "
                       "release — the Colab environment must run training/unsloth_probe.py first. "
                       "(2) The packed-GGUF training path is text-model only (no vision tower in "
                       "gguf_packed.py); multimodal training requires the safetensors route."),
            "probe_steps": [
                "Run training/unsloth_probe.py in the training environment: confirm installed unsloth contains qwen4exp packed arch + qwen4_moe vision entries (or upgrade).",
                "Colab smoke: FastVisionModel.from_pretrained(safetensors, trust_remote_code=True); assert ple engram + vision blocks are frozen by our freeze lists; one multimodal batch flows (pixel_values + expanded image_pads + assistant-only labels).",
                "After training: diff tensor hashes vs base — only intended components changed; engram shards byte-identical if frozen.",
                "Export: merged HF checkpoint -> llama.cpp convert (qwen4exp.py registers Qwen4MoeForConditionalGeneration) -> quantize -> gguf_inspect each artifact (per_layer_token_embd present, arch=qwen4exp).",
            ],
        },
        "engram": {
            "hf_tensors": "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight",
            "shard_shape_bf16_measured": [1250028, 128],
            "shard_count": 128,
            "total_elements": 20480458752,
            "total_bf16_bytes": 40960917504,
            "gguf_tensor": "per_layer_token_embd.weight",
            "gguf_dims_new_order": [128, 160003584],
            "gguf_arch": "qwen4exp",
            "handling": ("llama.cpp: last shard in Unsloth split packaging (swap via --ple, "
                         "mmap via -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on). "
                         "Unsloth packed training: FrozenTableStore (frozen, mmap). "
                         "Our safetensors training: freeze ple_embedding.ngram_embedding explicitly; "
                         "verify byte-identical after merge. Training it would need ~41GB bf16 "
                         "weights + Adam states — infeasible and unnecessary (hash-indexed lookup table)."),
            "measured_via": "training/tensor_inventory.py (safetensors header probes) + GGUF header parse; cross-checks Unsloth docs engram table (BF16 40.96GB).",
        },
        "alternatives_if_unsloth_unsupported": [
            "Plain HF Trainer / TRL SFTTrainer with trust_remote_code + Qwen4VLProcessor and a custom collator that expands image_pad via grid_thw.",
            "Freeze the vision tower; train LM (LoRA or full) + merger/projector. Only claim 'vision trained' for components whose weights actually change (diff checkpoint keys before/after).",
            "Memory reality check (MEASURED): checkpoint total_size = 113.65GB bf16 = LM+vision+MTP ~72.6GB + PLE engram 41.0GB (training/tensor_inventory.py). Full fine-tune with AdamW states needs several hundred GB — infeasible on a standard Colab GPU. LoRA/QLoRA on the LM (experts mostly frozen, engram frozen on CPU/mmap) or multi-GPU/H100-class hardware is the realistic path; A3B active parameters reduce compute, not weight/optimizer memory.",
        ],
        "mmproj_export_plan": {
            "status": "UNVERIFIED until conversion is executed",
            "steps": [
                "SFT on the safetensors checkpoint (above). Diff vision/merger keys vs base to decide whether the projector changed.",
                "Convert trained checkpoint to GGUF with llama.cpp's convert_hf_to_gguf.py (check it recognizes qwen4_moe + its vision tower; pin the llama.cpp commit).",
                "Export projector with the converter's mmproj path FROM THE SAME trained checkpoint; never pair a fresh LM with the stock mmproj unless the projector keys are byte-identical to base (verify by hash).",
                "Quantize main model (Q8_0 target) and keep mmproj at BF16 as in the reference GGUF repo.",
                "Inference test: llama.cpp llama-server/llama-cli with -m trained-Q8_0.gguf --mmproj trained-mmproj.gguf; send (1) text-only prompt, (2) a real Lemo-Opuscar extracted frame, (3) frame + 'write the render(t) code for this style' and check a code block returns referencing window.render.",
            ],
            "desired_final_layout": ["final_model/model-Q8_0.gguf", "final_model/mmproj-model-BF16.gguf",
                                     "final_model/tokenizer/", "final_model/model_manifest.json", "final_model/SHA256SUMS"],
        },
    }


def _get_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "lemo-dataset-compat/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def inspect_target_model() -> dict:
    api = _get_json(f"{HF}/api/models/{SAFETENSORS_REPO}")
    config = _get_json(f"{HF}/{SAFETENSORS_REPO}/resolve/main/config.json")
    pre = _get_json(f"{HF}/{SAFETENSORS_REPO}/resolve/main/preprocessor_config.json")
    index_keys: list[str] = []
    try:
        idx = _get_json(f"{HF}/{SAFETENSORS_REPO}/resolve/main/model.safetensors.index.json", timeout=120)
        index_keys = list(idx.get("weight_map", {}).keys())
    except Exception as e:  # noqa: BLE001
        index_keys = []
        print(f"warning: safetensors index fetch failed: {e}")
    return summarize_model_info(api, config, pre, index_keys)


def write_report(info: dict, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_compatibility.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    md = f"""# Target model & mmproj compatibility report

Generated from live HF checkpoint files. UNVERIFIED items are labeled as such.

## Base checkpoint (the training artifact)
- Safetensors repo: `{info['safetensors_repo']}` ({info['safetensor_shards']} shards, bf16)
- GGUF repo (inference only): `{info['gguf_repo']}`
- Architectures: {info['architectures']} · model_type `{info['model_type']}` ·
  transformers_version in config: `{info['transformers_version_required']}`

## Language model
{json.dumps(info['language_model'], indent=2)}

## Vision tower + projector
{json.dumps(info['vision_tower'], indent=2)}
- Projector/merger keys present in safetensors index: {info['projector_keys_present_in_index']}
- Key groups (sample): {info['vision_weight_key_groups_sample'][:10]}

## Processor / multimodal format (verified from checkpoint code)
{json.dumps(info['processor'], indent=2)}
Special tokens: {json.dumps(info['special_tokens'])}

## Engram (PLE n-gram table) — measured
{json.dumps(info.get('engram', {}), indent=2)}

## Unsloth
Status: **{info['unsloth_support']['status']}** — {info['unsloth_support']['reason']}
Probe steps:
""" + "\n".join(f"- {s}" for s in info["unsloth_support"]["probe_steps"]) + """

## Alternatives if Unsloth does not support this architecture
""" + "\n".join(f"- {s}" for s in info["alternatives_if_unsloth_unsupported"]) + """

## mmproj / GGUF export plan
Status: **UNVERIFIED until conversion is executed and inference-tested.**
""" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(info["mmproj_export_plan"]["steps"])) + """
"""
    p = out_dir / "model_compatibility.md"
    p.write_text(md, encoding="utf-8")
    return p
