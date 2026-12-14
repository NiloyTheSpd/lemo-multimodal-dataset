"""Minimal GGUF header inspector (no tensor data needed).

Parses a GGUF v3 header + tensor infos from a local file or from a fetched
prefix (--range-bytes, e.g. for inspecting a remote 59GB file's header).
Reports architecture, file_type, split metadata, and tensor inventory —
in particular per_layer_token_embd.weight (the PLE n-gram/enram table):
presence, dims, quantization type. This is the validator used after every
export step; file creation alone is never trusted.
"""
from __future__ import annotations

import argparse
import json
import struct
import urllib.request
from pathlib import Path

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3", 6: "Q5_0",
    7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
    13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "IQ1_M", 25: "IQ3_XS", 26: "IQ2_M", 27: "IQ8_1",
    28: "MXFP4", 29: "GGTQ", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
}
FTYPE = {0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1",
         6: "MOSTLY_Q5_0", 7: "MOSTLY_Q8_0", 8: "MOSTLY_Q5_1", 9: "MOSTLY_Q2_K",
         10: "MOSTLY_Q3_K", 11: "MOSTLY_Q4_K", 12: "MOSTLY_Q5_K", 13: "MOSTLY_Q6_K",
         14: "MOSTLY_Q8_K", 15: "MOSTLY_IQ2_XXS", 16: "MOSTLY_IQ2_XS",
         17: "MOSTLY_IQ3_XXS", 18: "MOSTLY_IQ1_S", 19: "MOSTLY_IQ4_NL",
         20: "MOSTLY_IQ3_S", 21: "MOSTLY_IQ2_S", 22: "MOSTLY_IQ4_XS",
         23: "MOSTLY_IQ1_M", 24: "MOSTLY_IQ3_XS", 25: "MOSTLY_IQ2_M"}


class GGUFHeader:
    def __init__(self, data: bytes):
        self.data = data
        self.off = 0
        if data[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        self.off = 4
        self.version = self._rd("<I")
        self.tensor_count = self._rd("<Q")
        self.kv_count = self._rd("<Q")
        self.kv: dict = {}
        for _ in range(self.kv_count):
            k = self._rdstr()
            t = self._rd("<I")
            self.kv[k] = self._rdval(t)
        self.tensor_info_start = self.off
        self.tensors = []
        for _ in range(self.tensor_count):
            name = self._rdstr()
            nd = self._rd("<I")
            dims = [self._rd("<Q") for _ in range(nd)]
            typ = self._rd("<I")
            toff = self._rd("<Q")
            self.tensors.append({"name": name, "dims": dims, "type_id": typ,
                                 "type": GGML_TYPES.get(typ, f"type{typ}"), "offset": toff})

    def _rd(self, fmt):
        sz = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, self.data, self.off)
        self.off += sz
        return v[0]

    def _rdstr(self):
        n = self._rd("<Q")
        s = self.data[self.off:self.off + n]
        self.off += n
        return s.decode("utf-8", "replace")

    def _rdval(self, t):
        sizes = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
                 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1),
                 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
        if t in sizes:
            return self._rd(sizes[t][0])
        if t == 8:
            return self._rdstr()
        if t == 9:
            et = self._rd("<I")
            n = self._rd("<Q")
            if n <= 64:
                return [self._rdval(et) for _ in range(n)]
            # skip large arrays (tokenizer vocab etc.)
            for _ in range(n):
                self._skipval(et)
            return f"<array[{n}] of type {et}>"
        raise ValueError(f"unknown GGUF type {t} at offset {self.off}")

    def _skipval(self, t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            self.off += sizes[t]
            return
        if t == 8:
            n = self._rd("<Q")
            self.off += n
            return
        if t == 9:
            et = self._rd("<I")
            n = self._rd("<Q")
            for _ in range(n):
                self._skipval(et)
            return
        raise ValueError(f"unknown GGUF type {t} at offset {self.off}")

    def summary(self, file_size: int | None = None) -> dict:
        ple = [t for t in self.tensors if "per_layer_token_embd" in t["name"]]
        out = {
            "version": self.version,
            "architecture": self.kv.get("general.architecture"),
            "name": self.kv.get("general.name"),
            "file_type": FTYPE.get(self.kv.get("general.file_type"), self.kv.get("general.file_type")),
            "file_type_id": self.kv.get("general.file_type"),
            "split_no": self.kv.get("split.no"),
            "split_count": self.kv.get("split.count") or self.kv.get("split.tensors.count"),
            "tensor_count": self.tensor_count,
            "kv_count": self.kv_count,
            "ple_tensors": ple,
            "has_engram": bool(ple),
            "tensor_names_sample": [t["name"] for t in self.tensors[:5]],
        }
        if file_size is not None:
            ordered = sorted(self.tensors, key=lambda t: t["offset"])
            spans = {}
            for i, t in enumerate(ordered):
                end = ordered[i + 1]["offset"] if i + 1 < len(ordered) else file_size
                spans[t["name"]] = max(0, end - t["offset"])
            out["tensor_bytes"] = spans
            if ple:
                out["engram_bytes"] = spans.get(ple[0]["name"])
            out["file_size"] = file_size
        return out


def inspect_path(path: str | Path, range_bytes: int | None = None) -> dict:
    p = Path(path)
    if range_bytes:
        req = urllib.request.Request(str(p), headers={"Range": f"bytes=0-{range_bytes - 1}",
                                                      "User-Agent": "gguf-inspect"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        return GGUFHeader(data).summary()
    data = p.read_bytes()
    return GGUFHeader(data).summary(file_size=len(data))


def main():
    ap = argparse.ArgumentParser(description="Inspect GGUF header (arch, engram tensor, types)")
    ap.add_argument("path", help="local GGUF path or https URL")
    ap.add_argument("--range-bytes", type=int, default=None, help="for URLs: fetch only this prefix")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.path.startswith("http"):
        if not a.range_bytes:
            a.range_bytes = 64 * 1024 * 1024
        s = inspect_path(a.path, range_bytes=a.range_bytes)
    else:
        s = inspect_path(a.path)
    txt = json.dumps(s, indent=2, default=str)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
