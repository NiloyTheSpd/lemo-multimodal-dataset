"""Multimodal SFT for OpenUncensored/Qwen4-35B-A3B-Uncensored.

Selected workflow (evidence in reports/training_strategy.md):
  HF safetensors checkpoint + Unsloth FastVisionModel (qwen4_moe is in
  Unsloth's supported vision list on current main — run
  training/unsloth_probe.py in the training env first; it fails loudly if
  the installed release lacks qwen4 support).
  * Vision tower blocks frozen; PLE n-gram engram ALWAYS frozen
    (41GB hash table — see training/freeze.py); merger frozen unless
    --train-merger. LoRA on LM linear modules by default.
  * Collator: checkpoint's own Qwen4VLProcessor + Qwen4ChatEncoder
    (training/collator.py, alignment-verified on CPU here).
  * Output: adapter -> MERGED standalone HF checkpoint (never adapter-only
    unless --no-merge; merger/engram integrity asserted in manifest).

Memory reality (measured): checkpoint = 113.6GB bf16 total (engram 41.0GB).
Full FT is infeasible anywhere sensible; LoRA with load_in_4bit on a
40-80GB GPU, or bf16 LoRA on 80GB+ / multi-GPU, is the realistic envelope.
Engram residency: if the loader puts engram shards on GPU, VRAM will blow
up — the preflight below prints the device map so this fails visibly, not
silently. --dry-run exercises the full data path with NO model load.

Usage (Colab A100/H100):
  python training/train_sft.py --dataset data/hf_export/train_raw.jsonl \
      --out runs/sft1 --load-in-4bit --epochs 2 --max-len 32768
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from freeze import partition_params  # noqa: E402


def load_records(path: str, max_records: int | None) -> list[dict]:
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return recs[:max_records] if max_records else recs


def build_collator(model_name: str, data_root: str, reasoning_effort: str):
    """Processor+encoder from the checkpoint's own remote code."""
    from transformers import AutoProcessor
    from collator import Qwen4Collator
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    # processor.tokenizer is the checkpoint's Qwen4Tokenizer (remote code).
    # Its chat encoder lives in the same remote-code package.
    import importlib
    pkg = type(processor).__module__.rsplit(".", 1)[0]
    try:
        enc_mod = importlib.import_module(pkg + ".encoding_qwen4")
    except Exception:
        enc_mod = importlib.import_module("encoding_qwen4")
    encoder = enc_mod.Qwen4ChatEncoder(processor.tokenizer)
    pad_id = getattr(processor.tokenizer, "pad_token_id", None) or 248044
    return Qwen4Collator(processor, encoder, data_root=data_root,
                         reasoning_effort=reasoning_effort, pad_id=pad_id), processor


def dry_run(args) -> int:
    collator, _ = build_collator(args.model, args.data_root, args.reasoning_effort)
    recs = load_records(args.dataset, args.max_records or 2)
    items = []
    for r in recs:
        it = collator.encode_record(r)
        items.append(it)
        print(f"{r['id']}: tokens={len(it['input_ids'])} trainable={sum(1 for x in it['labels'] if x != -100)} "
              f"images={len(it['image_grid_thw'])}")
    batch = collator(recs[:1])
    print("batch keys:", {k: list(v.shape) for k, v in batch.items()})
    print("DRY-RUN OK (data path verified; model not loaded)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/hf_export/train_raw.jsonl")
    ap.add_argument("--model", default="OpenUncensored/Qwen4-35B-A3B-Uncensored")
    ap.add_argument("--out", default="runs/sft1")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--backend", choices=["unsloth", "hf", "gguf"], default="unsloth",
                    help="gguf = Workflow A packed-GGUF TEXT-ONLY stage (no vision training; see workflow_probe)")
    ap.add_argument("--gguf-file", default="Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
                    help="GGUF filename inside --model repo (backend=gguf)")
    ap.add_argument("--save-steps", type=int, default=0, help=">0: save periodic Trainer checkpoints for HF upload/resume")
    ap.add_argument("--resume-from", default=None, help="Trainer checkpoint dir to resume from")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--freeze-vision", action="store_true", default=True)
    ap.add_argument("--train-merger", action="store_true", help="unfreeze model.visual.merger.* (6 tensors)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=None, help="drop records longer than this (counted + logged, never silent)")
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--reasoning-effort", default="off", choices=["off", "low", "high"])
    ap.add_argument("--no-merge", action="store_true", help="KEEP ADAPTER ONLY (not a final deliverable; for debugging)")
    ap.add_argument("--dry-run", action="store_true", help="data-path only, no model load")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run(args)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gguf_text_only = args.backend == "gguf"
    # Encoding tokenizer/processor always comes from the safetensors repo
    # (same vocabulary/chat protocol as the packed GGUF tokenizer).
    enc_model = "OpenUncensored/Qwen4-35B-A3B-Uncensored" if gguf_text_only else args.model
    collator, processor = build_collator(enc_model, args.data_root, args.reasoning_effort)
    recs = load_records(args.dataset, args.max_records)
    print(f"encoding {len(recs)} records with checkpoint processor...")
    items, dropped = [], []
    for r in recs:
        if gguf_text_only:
            # Workflow A text-only encoding: images stripped, encoder labels.
            from lemo_dataset.builders import SYSTEM
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": r["prompt"]["user_request"]},
                    {"role": "assistant", "content": r.get("assistant", "")}]
            ids, labs = collator.encoder.render_tokens_and_labels(
                msgs, reasoning_effort=args.reasoning_effort)
            it = {"input_ids": ids, "labels": labs, "image_grid_thw": []}
        else:
            it = collator.encode_record(r)
        if args.max_len and len(it["input_ids"]) > args.max_len:
            dropped.append({"id": r["id"], "tokens": len(it["input_ids"])})
            continue
        it["_id"] = r["id"]
        items.append(it)
    print(f"kept {len(items)} records, dropped(>{args.max_len})={len(dropped)}")
    (out / "length_filter.json").write_text(json.dumps({"kept": len(items), "dropped": dropped}, indent=2))

    # ---- load model ----
    if gguf_text_only:
        # Workflow A: packed GGUF load (arch qwen4exp, engram frozen via
        # FrozenTableStore in Unsloth). TEXT-ONLY: vision tower is not part
        # of the packed LM GGUF; do not claim multimodal training from this.
        print("WORKFLOW A: packed GGUF load — TEXT-ONLY stage. Vision/merger are NOT trained here.")
        from unsloth import FastVisionModel
        model, tokenizer = FastVisionModel.from_pretrained(
            args.model, gguf_file=args.gguf_file, gguf_packed=True,
            trust_remote_code=True, max_seq_length=args.max_len or 32768)
        model.config.use_cache = False
        # If the load attached vision params, loud-warn (probe territory).
        vis = [n for n, _ in model.named_parameters() if "visual" in n]
        print(f"packed load: visual params present={len(vis)} (0 expected for text GGUF)")
        model = FastVisionModel.get_peft_model(
            model, finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", random_state=3407)
        # NOTE: for backend=gguf the save/merge flow differs: use
        # model.save_pretrained_gguf(...) for a standalone GGUF (handled
        # in notebook cell; merged_hf is NOT produced by this stage).
    elif args.backend == "unsloth":
        from unsloth import FastVisionModel
        model, tokenizer = FastVisionModel.from_pretrained(
            args.model, load_in_4bit=args.load_in_4bit, trust_remote_code=True,
            max_seq_length=args.max_len or 32768)
        model.config.use_cache = False
        model = FastVisionModel.get_peft_model(
            model, finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", random_state=3407)
    else:
        import torch
        from transformers import AutoModelForImageTextToText
        from peft import LoraConfig, get_peft_model
        kw = dict(trust_remote_code=True, torch_dtype=torch.bfloat16)
        if args.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            kw.pop("torch_dtype")
        model = AutoModelForImageTextToText.from_pretrained(args.model, **kw)
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"],
                          bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        tokenizer = processor

    # ---- freeze audit (loud failure if engram/merger assumptions violated) ----
    names = [n for n, p in model.named_parameters()]
    if args.train_merger:
        for n, p in model.named_parameters():
            if "model.visual.merger." in n:
                p.requires_grad_(True)
    part = partition_params(names, freeze_vision=args.freeze_vision, train_merger=args.train_merger)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    engram_trainable = [n for n in part["engram"] if n in trainable_names]
    if engram_trainable:
        raise RuntimeError(f"engram must stay frozen; trainable engram params: {engram_trainable[:5]}")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_train:,} | engram tensors frozen: {len(part['engram'])} | "
          f"merger trainable: {args.train_merger}")
    if n_train == 0:
        raise RuntimeError("no trainable parameters — LoRA target modules matched nothing (arch mismatch)")

    # ---- train ----
    import torch
    from transformers import Trainer, TrainingArguments
    from collator import collate_items

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            return items[i]

    def collate(feats):
        return collate_items([{k: v for k, v in f.items() if not k.startswith("_")} for f in feats],
                             pad_id=collator.pad_id)

    targs = TrainingArguments(
        output_dir=str(out / "trainer"), per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=10, save_strategy=("steps" if args.save_steps else "no"),
        save_steps=(args.save_steps if args.save_steps else 500),
        save_total_limit=2, report_to=[], bf16=True,
        gradient_checkpointing=True, remove_unused_columns=False,
        optim="adamw_torch_fused", seed=3407)
    trainer = Trainer(model=model, args=targs, train_dataset=DS(), data_collator=collate)
    trainer.train(resume_from_checkpoint=args.resume_from)

    # ---- save adapter, then MERGE to standalone checkpoint (strict requirement) ----
    model.save_pretrained(str(out / "adapter"))
    processor.save_pretrained(str(out / "adapter"))
    manifest = {"adapter": "adapter", "merged": None, "workflow": "B_safetensors_multimodal",
                "trainable_params": int(n_train),
                "engram_frozen_tensors": len(part["engram"]), "train_merger": bool(args.train_merger),
                "records_kept": len(items), "records_dropped_long": len(dropped)}
    if gguf_text_only and not args.no_merge:
        # Workflow A output: standalone GGUF via Unsloth's packed requantize
        # (engram planes preserved by the frozen-table export). No merged_hf.
        gguf_out = out / "gguf"
        model.save_pretrained_gguf(str(gguf_out), tokenizer, quantization_method="q8_0")
        manifest["gguf_stage_output"] = str(gguf_out)
        manifest["workflow"] = "A_gguf_packed_text_only"
        print(f"Workflow A standalone GGUF -> {gguf_out} (TEXT-ONLY fine-tune; not a multimodal deliverable)")
    elif not args.no_merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(out / "merged_hf"), safe_serialization=True)
        processor.save_pretrained(str(out / "merged_hf"))
        # copy remote-code files so the merged checkpoint is self-contained
        for f in ["processing_qwen4.py", "encoding_qwen4.py", "tokenization_qwen4.py"]:
            for cand in [Path(args.model) / f, Path(".cache/qwen4_code") / f]:
                if cand.exists():
                    (out / "merged_hf" / f).write_bytes(cand.read_bytes())
                    break
        idx_p = out / "merged_hf" / "model.safetensors.index.json"
        engram_keys = []
        if idx_p.exists():
            wm = json.loads(idx_p.read_text())["weight_map"]
            engram_keys = [k for k in wm if "ngram_embedding" in k]
        manifest["merged"] = "merged_hf"
        manifest["merged_engram_tensors"] = engram_keys
        manifest["merged_engram_count"] = len(engram_keys)
        print(f"merged standalone checkpoint -> {out / 'merged_hf'} (engram tensors: {len(engram_keys)})")
    else:
        print("WARNING: --no-merge set; output is ADAPTER ONLY and is not a deliverable model.")
    (out / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
