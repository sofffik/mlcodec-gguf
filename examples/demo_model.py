"""Make a tiny model to try the gguf-* commands on. Nothing is downloaded.

    python demo_model.py [FOLDER]        # default: demo

Writes
    FOLDER/weights/model.safetensors     random bf16 weights: two layers with the tensor names of a Llama model
    FOLDER/quants/Tiny-Q4_K_M.gguf       three quants of these weights
    FOLDER/quants/Tiny-Q6_K.gguf
    FOLDER/quants/Tiny-IQ4_XS.gguf
    FOLDER/quants/Tiny.imatrix           the importance matrix the quants were made with

The weights are random, so the model says nothing useful, but the files have the real formats. The blocks are written by
the quantiser search inside mlcodec-gguf, a port of the one in llama.cpp. Real quants come from llama.cpp itself.
Needs mlcodec-gguf. Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md)."""
import json
import os
import struct
import sys

import numpy as np
from mlcodec_gguf import _ggufq

ROWS, COLS, HEADS, VOCAB = 256, 1024, 4, 2000
ROLES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
         "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
TYPE_ID = {"F32": 0, "Q4_K": 12, "Q6_K": 14, "IQ4_XS": 23}


def bf16(values):
    """float32 -> (the 16 bits kept, their value as float32)"""
    bits = (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return bits, (bits.astype(np.uint32) << 16).view(np.float32)


def write_safetensors(path, tensors):
    header, offset = {}, 0
    for name, bits in tensors.items():
        header[name] = {"dtype": "BF16", "shape": list(bits.shape), "data_offsets": [offset, offset + bits.nbytes]}
        offset += bits.nbytes
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for bits in tensors.values():
            f.write(bits.tobytes())


def write_gguf(path, meta, tensors):
    """tensors: [(name, type, (rows, cols) or (cols,), bytes)]"""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        out += text(key)
        if isinstance(value, str): out += struct.pack("<I", 8) + text(value)
        elif isinstance(value, int): out += struct.pack("<II", 4, value)
        else: out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(text, value))      # a list of strings
    offset, padded = 0, []
    for name, kind, shape, data in tensors:
        out += text(name) + struct.pack("<I%dQ" % len(shape), len(shape), *shape[::-1]) + struct.pack("<IQ", TYPE_ID[kind], offset)
        padded.append(data + b"\0" * (-len(data) % 32))
        offset += len(padded[-1])
    out += b"\0" * (-len(out) % 32)
    with open(path, "wb") as f:
        f.write(out + b"".join(padded))


def write_imatrix(path, matrix):
    """llama.cpp's older binary format: for every tensor its name, a call count and one number a column"""
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(matrix)))
        for name, column in matrix.items():
            f.write(struct.pack("<i", len(name)) + name.encode() + struct.pack("<ii", 1, len(column)) + column.tobytes())


def quantise(kind, weights, column):
    """the block bytes of a (rows, cols) table, with the importance of each column or None"""
    x = weights.reshape(-1, 256)
    importance = None if column is None else np.tile(column, weights.shape[0]).reshape(-1, 256)
    if kind == "IQ4_XS":
        return _ggufq.requant(kind, x, importance).tobytes()
    size, _weights, codes = _ggufq.info(kind)
    blocks = np.zeros((len(x), size), np.uint8)
    law = _ggufq.lawpred(kind, x) if importance is None else _ggufq.lawpred_w(kind, x, importance)[0]
    _ggufq.lawput(kind, blocks, law)
    return _ggufq.decode(kind, blocks, x, np.zeros((len(x), codes), np.int16)).tobytes()


def rope_order(a):
    """llama.cpp's converter reorders the rows of attn_q and attn_k"""
    return a.reshape(HEADS, 2, ROWS // HEADS // 2, COLS).swapaxes(1, 2).reshape(ROWS, COLS)


def make(folder="demo", seed=0, name="Tiny"):
    """-> (the weights file, [the quant files], the matrix file)"""
    rng = np.random.default_rng(seed)
    weights, table, matrix = {}, [], {}
    bits, value = bf16(rng.standard_normal((VOCAB, COLS)) * 0.02)
    weights["model.embed_tokens.weight"] = bits
    table.append(("token_embd.weight", value))
    for layer in range(2):
        bits, value = bf16(1 + 0.1 * rng.standard_normal(COLS))
        weights["model.layers.%d.input_layernorm.weight" % layer] = bits
        table.append(("blk.%d.attn_norm.weight" % layer, value))
        for role, source in ROLES.items():
            bits, value = bf16(rng.standard_normal((ROWS, COLS)) * 0.02)
            weights["model.layers.%d.%s.weight" % (layer, source)] = bits
            gguf_name = "blk.%d.%s.weight" % (layer, role)
            table.append((gguf_name, rope_order(value) if role in ("attn_q", "attn_k") else value))
            matrix[gguf_name] = np.exp(rng.standard_normal(COLS)).astype(np.float32)
    os.makedirs(os.path.join(folder, "weights"), exist_ok=True)
    os.makedirs(os.path.join(folder, "quants"), exist_ok=True)
    weights_file = os.path.join(folder, "weights", "model.safetensors")
    matrix_file = os.path.join(folder, "quants", name + ".imatrix")
    write_safetensors(weights_file, weights)
    write_imatrix(matrix_file, matrix)
    # Q4_K_M is a mix: most tensors in Q4_K, a few sensitive ones in Q6_K
    mixes = {"Q4_K_M": lambda t: "Q6_K" if "attn_v" in t or "ffn_down" in t else "Q4_K", "Q6_K": lambda t: "Q6_K", "IQ4_XS": lambda t: "IQ4_XS"}
    files = []
    for mix, kind_of in mixes.items():
        tensors = []
        for tensor, value in table:
            if value.ndim == 1: tensors.append((tensor, "F32", value.shape, value.tobytes()))
            else: tensors.append((tensor, kind_of(tensor), value.shape, quantise(kind_of(tensor), value, matrix.get(tensor))))
        meta = {"general.architecture": "llama", "general.name": name, "llama.block_count": 2, "llama.embedding_length": COLS,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["token%d" % i for i in range(VOCAB)]}
        files.append(os.path.join(folder, "quants", "%s-%s.gguf" % (name, mix)))
        write_gguf(files[-1], meta, tensors)
    return weights_file, files, matrix_file


if __name__ == "__main__":
    weights_file, files, matrix_file = make(*sys.argv[1:2])
    for path in [weights_file] + files + [matrix_file]:
        print("%10d bytes  %s" % (os.path.getsize(path), path.replace(os.sep, "/")))
