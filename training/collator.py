"""Multimodal SFT collator for Qwen4VLProcessor (checkpoint remote code).

Verified alignment strategy (see scripts/processor_smoke.py):
  1. Encoder (encoding_qwen4.py) renders placeholder-stage ids+labels:
     exactly one <|image_pad|> (248056) per image; assistant content labeled,
     everything else -100.
  2. Processor.apply_chat_template(tokenize=True, return_dict=True) expands
     each placeholder to (grid_h*grid_w/merge^2) pads and yields pixel_values
     + image_grid_thw, in reading order.
  3. Labels are walked from placeholder space into expanded space: pads get
     -100, other tokens keep encoder label (id if trainable else -100).
Length checks assert the walk consumes the expanded sequence exactly, so a
processor/encoder mismatch fails loudly instead of training on wrong labels.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lemo_dataset.builders import to_hf_messages  # noqa: E402

IMAGE_PAD_ID = 248056


def _seq0(x) -> list:
    """First sequence from tensor/list batch output (robust to both)."""
    if hasattr(x, "tolist"):
        x = x.tolist()
    if x and isinstance(x[0], (list, tuple)):
        return list(x[0])
    return list(x)


def expand_labels(placeholder_ids, placeholder_labels, expanded_ids, image_token_counts):
    labels = []
    cursor = 0
    img = 0
    for pid, lab in zip(placeholder_ids, placeholder_labels):
        if pid == IMAGE_PAD_ID:
            if img >= len(image_token_counts):
                raise ValueError("more image pads in placeholder ids than images from processor")
            n = image_token_counts[img]
            img += 1
            labels.extend([-100] * n)
            cursor += n
        else:
            if cursor >= len(expanded_ids):
                raise ValueError("expanded ids exhausted during label walk")
            labels.append(expanded_ids[cursor] if lab != -100 else -100)
            cursor += 1
    if cursor != len(expanded_ids):
        raise ValueError(f"label walk consumed {cursor} of {len(expanded_ids)} expanded tokens "
                         f"(images={img}/{len(image_token_counts)}) — encoder/processor mismatch")
    return labels


def image_token_counts(grid_thw, merge_size: int = 2) -> list[int]:
    out = []
    for g in grid_thw:
        t, h, w = int(g[0]), int(g[1]), int(g[2])
        out.append((t * h * w) // (merge_size * merge_size))
    return out


class Qwen4Collator:
    def __init__(self, processor, encoder, data_root: str = "data",
                 reasoning_effort: str = "off", pad_id: int = 248044, merge_size: int = 2):
        self.processor = processor
        self.encoder = encoder
        self.data_root = data_root
        self.reasoning_effort = reasoning_effort
        self.pad_id = pad_id
        self.merge_size = merge_size

    def encode_record(self, record: dict) -> dict:
        msgs = to_hf_messages(record, base_dir=self.data_root)
        ph_ids, ph_labels = self.encoder.render_tokens_and_labels(
            msgs, reasoning_effort=self.reasoning_effort)
        out = self.processor.apply_chat_template(
            msgs, tokenize=True, return_dict=True, reasoning_effort=self.reasoning_effort)
        exp_ids = _seq0(out["input_ids"])
        grid = out.get("image_grid_thw")
        if grid is None:
            grid_list = []
        elif hasattr(grid, "tolist"):
            grid_list = grid.tolist()
        else:
            grid_list = [list(g) for g in grid]
        counts = image_token_counts(grid_list, self.merge_size)
        labels = expand_labels(ph_ids, ph_labels, exp_ids, counts)
        item = {"input_ids": exp_ids, "labels": labels, "image_grid_thw": grid_list}
        if "pixel_values" in out and out["pixel_values"] is not None:
            item["pixel_values"] = out["pixel_values"]
        if "mm_token_type_ids" in out and out["mm_token_type_ids"] is not None:
            item["mm_token_type_ids"] = _seq0(out["mm_token_type_ids"])
        return item

    def __call__(self, records: list[dict]) -> dict:
        items = [self.encode_record(r) for r in records]
        return collate_items(items, self.pad_id)


def collate_items(items: list[dict], pad_id: int = 248044) -> dict:
    """Pad/merge PRE-ENCODED items (train_sft path: encode once, batch many)."""
    import torch
    maxlen = max(len(i["input_ids"]) for i in items)
    input_ids, labels, attn = [], [], []
    for it in items:
        n = len(it["input_ids"])
        pad = maxlen - n
        input_ids.append(it["input_ids"] + [pad_id] * pad)
        labels.append(it["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }
    pvs = [i["pixel_values"] for i in items if "pixel_values" in i]
    if pvs:
        batch["pixel_values"] = torch.cat(
            [p if hasattr(p, "shape") else torch.tensor(p) for p in pvs], dim=0)
        grids = [g for i in items for g in i["image_grid_thw"]]
        if grids:
            batch["image_grid_thw"] = torch.tensor(grids, dtype=torch.long)
    if items and all("mm_token_type_ids" in i for i in items):
        mmax = max(len(i["mm_token_type_ids"]) for i in items)
        batch["mm_token_type_ids"] = torch.tensor(
            [i["mm_token_type_ids"] + [0] * (mmax - len(i["mm_token_type_ids"])) for i in items],
            dtype=torch.long)
    return batch
