"""Parameter freeze partitioning for Qwen4MoeForConditionalGeneration.

Measured checkpoint layout (training/tensor_inventory.py):
  * Engram: model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_*.weight
    (128 BF16 shards, 20.48B elements / 41GB). ALWAYS frozen in our workflow:
    Unsloth's GGUF path freezes it via FrozenTableStore; training it in the
    safetensors path would need its grads + Adam states (~160GB+) and the
    table is a hash-indexed lookup other components read — freezing preserves
    the pretrained function exactly. Verified post-training by hash diff.
  * Vision tower: model.visual.blocks.* (324 tensors) — frozen by default
    (visual understanding already strong; 33B-scale vision FT is out of scope).
  * Projector/merger: model.visual.merger.* (6 tensors) — optionally trainable
    (--train-merger) since it is the small alignment layer into the LM.
  * MTP head: mtp.* — frozen/excluded (inference draft module; not SFT target).
Everything else (LM incl. experts, hyper-connections, QSA, PLE projections
conv/key/query/value + norms) is LoRA/FT-eligible.
"""
from __future__ import annotations

import re

ENGRAM_RE = re.compile(r"ple_embedding\.ngram_embedding")
VISION_BLOCKS_RE = re.compile(r"model\.visual\.blocks\.")
MERGER_RE = re.compile(r"model\.visual\.merger\.")
MTP_RE = re.compile(r"^mtp\.|model\.mtp\.")


def partition_params(names, freeze_vision: bool = True, train_merger: bool = False) -> dict:
    frozen, trainable, engram, merger = [], [], [], []
    for n in names:
        if ENGRAM_RE.search(n):
            engram.append(n)
            frozen.append(n)
        elif MTP_RE.search(n):
            frozen.append(n)
        elif VISION_BLOCKS_RE.search(n) and freeze_vision:
            frozen.append(n)
        elif MERGER_RE.search(n):
            merger.append(n)
            (trainable if train_merger else frozen).append(n)
        else:
            trainable.append(n)
    return {"frozen": frozen, "trainable": trainable, "engram": engram, "merger": merger}


def apply_freezes(model, freeze_vision: bool = True, train_merger: bool = False) -> dict:
    part = partition_params([n for n, _ in model.named_parameters()], freeze_vision, train_merger)
    frozen_set = set(part["frozen"])
    for n, p in model.named_parameters():
        p.requires_grad_(n not in frozen_set)
    return {"frozen_count": len(part["frozen"]), "trainable_count": len(part["trainable"]),
            "engram_frozen": len(part["engram"]), "merger_trainable": train_merger,
            "engram_sample": part["engram"][:2], "merger_sample": part["merger"][:2]}
