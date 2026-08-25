#!/usr/bin/env python3
"""Compute bytes-read-per-generated-token (B_tok) from a GGUF tensor table.

Why not just use the file size:
  - GGUF metadata (tokenizer arrays especially) is megabytes and scales with
    vocab size, so it biases large-vocab models.
  - token_embd.weight is gathered one row per token, not streamed. It must be
    excluded -- BUT only when the model has a separate output.weight. When
    embeddings are tied, token_embd IS the output head and is fully streamed,
    so it must be kept.

Both corrections are vocab-correlated, so using file size tilts any
cross-model comparison toward whichever model has the smaller vocabulary.

Usage: gguf_btok.py <model.gguf> [<model.gguf> ...]
"""
import json
import struct
import sys

# GGUF metadata value type tags
(U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64) = range(13)

_FIXED = {
    U8: ("<B", 1), I8: ("<b", 1),
    U16: ("<H", 2), I16: ("<h", 2),
    U32: ("<I", 4), I32: ("<i", 4), F32: ("<f", 4),
    BOOL: ("<?", 1),
    U64: ("<Q", 8), I64: ("<q", 8), F64: ("<d", 8),
}

# ggml_type -> (block size in elements, bytes per block)
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 40),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}

TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16",
}


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def raw(self, n):
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError("truncated GGUF")
        return b

    def scalar(self, tag):
        fmt, size = _FIXED[tag]
        return struct.unpack(fmt, self.raw(size))[0]

    def string(self):
        n = self.scalar(U64)
        return self.raw(n).decode("utf-8", errors="replace")

    def value(self, tag):
        if tag == STRING:
            return self.string()
        if tag == ARRAY:
            elem = self.scalar(U32)
            count = self.scalar(U64)
            # Tokenizer arrays run to hundreds of thousands of entries and we
            # never need their contents -- skip cheaply where the width is known.
            if elem in _FIXED:
                _, size = _FIXED[elem]
                self.raw(size * count)
                return f"<array {TYPE_NAMES.get(elem, elem)} x{count}>"
            for _ in range(count):
                self.value(elem)
            return f"<array x{count}>"
        return self.scalar(tag)


def tensor_bytes(dims, ggml_type):
    n = 1
    for d in dims:
        n *= d
    blk, nbytes = GGML_TYPES[ggml_type]
    if n % blk:
        raise ValueError(f"element count {n} not divisible by block size {blk}")
    return (n // blk) * nbytes


def parse(path):
    with open(path, "rb") as fh:
        r = Reader(fh)
        if r.raw(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = r.scalar(U32)
        n_tensors = r.scalar(U64)
        n_kv = r.scalar(U64)

        meta = {}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.scalar(U32))

        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            ndim = r.scalar(U32)
            dims = [r.scalar(U64) for _ in range(ndim)]
            ttype = r.scalar(U32)
            r.scalar(U64)  # offset, unused
            tensors.append((name, dims, ttype, tensor_bytes(dims, ttype)))

    return version, meta, tensors


def report(path):
    version, meta, tensors = parse(path)
    by_name = {t[0]: t for t in tensors}

    total = sum(t[3] for t in tensors)
    embd = by_name.get("token_embd.weight")
    has_output = "output.weight" in by_name
    tied = embd is not None and not has_output

    # Subtract token_embd only when a separate output head exists. When tied,
    # token_embd doubles as the output projection and IS fully streamed.
    embd_bytes = embd[3] if embd else 0
    b_tok = total - (0 if tied or embd is None else embd_bytes)

    # Gemma 3n's per-layer embeddings (PLE). Shape is [n_layer * ple_dim, vocab]
    # -- a lookup table indexed by token id, exactly like token_embd, so one row
    # is gathered per token rather than the whole tensor being streamed. It is
    # never tied to an output head, so unlike token_embd it is always subtracted.
    #
    # This is not a rounding correction: on gemma-3n-E4B-it-Q4_K_M it is 1.762 of
    # 4.532 GB. Treating the file size as bytes-per-token would overstate B_tok by
    # 63.6% and inflate the measured GB/s by the same factor.
    gathered = 0
    for extra in ("per_layer_token_embd.weight",):
        t = by_name.get(extra)
        if t:
            gathered += t[3]
    b_tok -= gathered

    import os
    file_size = os.path.getsize(path)

    arch = meta.get("general.architecture", "?")
    ftype = meta.get("general.file_type", "?")
    vocab = None
    for k in meta:
        if k.endswith(".vocab_size"):
            vocab = meta[k]
    if vocab is None and embd:
        vocab = embd[1][-1]

    return {
        "path": path,
        "arch": arch,
        "gguf_version": version,
        "file_type": ftype,
        "vocab": vocab,
        "n_tensors": len(tensors),
        "file_bytes": file_size,
        "tensor_bytes": total,
        "metadata_bytes": file_size - total,
        "token_embd_bytes": embd_bytes,
        "token_embd_type": TYPE_NAMES.get(embd[2], embd[2]) if embd else None,
        "tied_embeddings": tied,
        "B_tok_bytes": b_tok,
        "B_tok_GB": b_tok / 1e9,
        "file_GB": file_size / 1e9,
        "file_size_error_pct": 100 * (file_size - b_tok) / b_tok,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = []
    for p in sys.argv[1:]:
        try:
            out.append(report(p))
        except Exception as exc:  # keep going across a matrix of models
            out.append({"path": p, "error": f"{type(exc).__name__}: {exc}"})
    print(json.dumps(out, indent=2))

    print("\n" + "=" * 100, file=sys.stderr)
    hdr = f"{'model':<34} {'arch':<14} {'file GB':>8} {'B_tok GB':>9} {'embd GB':>8} {'tied':>5} {'err%':>6}"
    print(hdr, file=sys.stderr)
    print("-" * 100, file=sys.stderr)
    for r in out:
        if "error" in r:
            print(f"{r['path'][:34]:<34} {r['error']}", file=sys.stderr)
            continue
        import os
        print(
            f"{os.path.basename(r['path'])[:34]:<34} {str(r['arch']):<14} "
            f"{r['file_GB']:>8.3f} {r['B_tok_GB']:>9.3f} "
            f"{r['token_embd_bytes']/1e9:>8.3f} {str(r['tied_embeddings']):>5} "
            f"{r['file_size_error_pct']:>6.1f}",
            file=sys.stderr,
        )
