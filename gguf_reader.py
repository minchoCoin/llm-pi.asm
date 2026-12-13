"""GGUF v3 reader and Qwen byte-level BPE tables for chat.c.

Adapted from llm.asm (see THIRD_PARTY.md).
"""
import os
import struct
from dataclasses import dataclass


class ExportError(ValueError):
    pass


GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_SCALARS = {i: struct.Struct("<" + fmt) for i, fmt in
                enumerate(("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")) if fmt}
REQUIRED_TOKENS = {
    198: "Ċ", 271: "ĊĊ", 872: "user", 77091: "assistant",
    151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>",
    151667: "<think>", 151668: "</think>",
}
EOS_IDS = (151645, 151643)


@dataclass(frozen=True)
class TensorInfo:
    dims: tuple  # GGML order: columns before rows
    ggml_type: int
    offset: int  # relative to the data section


class GGUFReader:
    """Read the GGUF index and metadata, leaving tensor payloads on disk."""

    def __init__(self, file):
        self.file = file
        self.size = os.fstat(file.fileno()).st_size
        magic, version, n_tensors, n_fields = self.unpack("4sIQQ")
        if (magic, version) != (b"GGUF", 3):
            raise ExportError("expected a little-endian GGUF v3 file")
        if 32 * n_tensors + 13 * n_fields > self.size - file.tell():
            raise ExportError("GGUF header counts exceed file size")

        self.metadata = {}
        for _ in range(n_fields):
            key = self.string(65535)
            if key in self.metadata:
                raise ExportError(f"duplicate GGUF metadata key {key!r}")
            self.metadata[key] = self.value(self.unpack("I")[0])

        self.alignment = self.field("general.alignment", int, 32)
        if self.alignment <= 0 or self.alignment % 8:
            raise ExportError("general.alignment must be a positive multiple of 8")
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string(64)
            if name in self.tensors:
                raise ExportError(f"duplicate GGUF tensor {name!r}")
            rank, = self.unpack("I")
            if not 1 <= rank <= 4:
                raise ExportError(f"{name}: invalid GGUF tensor rank {rank}")
            dims = self.unpack(f"{rank}Q")
            ggml_type, offset = self.unpack("IQ")
            if offset % self.alignment:
                raise ExportError(f"{name}: unaligned GGUF tensor offset {offset}")
            self.tensors[name] = TensorInfo(dims, ggml_type, offset)

        pos = file.tell()
        self.data_start = pos + (-pos % self.alignment)
        if self.data_start > self.size:
            raise ExportError("GGUF tensor data starts past end of file")

    def read(self, size):
        if size > self.size - self.file.tell():
            raise ExportError("truncated GGUF file")
        data = self.file.read(size)
        if len(data) != size:
            raise ExportError("truncated GGUF file")
        return data

    def unpack(self, fmt):
        spec = struct.Struct("<" + fmt)
        return spec.unpack(self.read(spec.size))

    def string(self, limit=None):
        size, = self.unpack("Q")
        if limit is not None and size > limit:
            raise ExportError(f"GGUF name exceeds {limit} bytes")
        return self.read(size).decode("utf-8")

    def value(self, kind):
        if kind == GGUF_STRING:
            return self.string()
        if kind == GGUF_ARRAY:
            elem, count = self.unpack("IQ")
            if elem == GGUF_STRING:
                if count * 8 > self.size - self.file.tell():
                    raise ExportError("GGUF string array extends past end of file")
                return [self.string() for _ in range(count)]
            if elem in GGUF_SCALARS:
                spec = GGUF_SCALARS[elem]
                return [item for item, in spec.iter_unpack(self.read(count * spec.size))]
            raise ExportError(f"unsupported GGUF array element type {elem}")
        if kind in GGUF_SCALARS:
            spec = GGUF_SCALARS[kind]
            return spec.unpack(self.read(spec.size))[0]
        raise ExportError(f"unsupported GGUF metadata type {kind}")

    def field(self, key, kind, default=None):
        value = self.metadata.get(key, default)
        if value is None:
            raise ExportError(f"missing GGUF metadata {key}")
        if type(value) is not kind:
            raise ExportError(f"{key}: expected {kind.__name__} metadata")
        return value


def uniform_head_count(gguf, key, layers, default=None):
    counts = gguf.metadata.get(key)
    if not isinstance(counts, list):
        return gguf.field(key, int, default)
    if (not counts or len(counts) != layers
            or any(type(count) is not int or count != counts[0] for count in counts)):
        raise ExportError(f"{key}: expected {layers} identical integer head counts")
    return counts[0]


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def qwen3_tokenizer(gguf):
    prefix = "tokenizer.ggml."
    if (gguf.field(prefix + "model", str) != "gpt2" or gguf.field(prefix + "pre", str) != "qwen2"
            or gguf.field(prefix + "add_bos_token", bool, False)
            or gguf.field(prefix + "add_eos_token", bool, False)
            or gguf.field(prefix + "eos_token_id", int) not in EOS_IDS):
        raise ExportError("expected stock Qwen3 (gpt2/qwen2) BPE and EOS IDs without automatic BOS/EOS")
    for suffix in ("eot_token_id", "eom_token_id"):
        key = prefix + suffix
        if key in gguf.metadata:
            tid = gguf.field(key, int)
            if tid not in EOS_IDS:
                raise ExportError(f"{key}: unsupported stop token ID {tid}; expected one of {EOS_IDS}")

    pieces = gguf.field(prefix + "tokens", list)
    types = gguf.field(prefix + "token_type", list)
    merges = gguf.field(prefix + "merges", list)
    if len(pieces) != len(types) or not all(isinstance(m, str) for m in merges):
        raise ExportError("invalid Qwen3 tokenizer token types or merge strings")
    for tid, piece in REQUIRED_TOKENS.items():
        kind = (1,) if tid < 151643 else (3, 4)
        if pieces[tid] != piece or types[tid] not in kind:
            raise ExportError(f"Qwen3 tokenizer: expected {piece!r} at ID {tid}")

    vocab, raw = {}, []
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    for tid, (piece, kind) in enumerate(zip(pieces, types)):
        if not isinstance(piece, str) or type(kind) is not int:
            raise ExportError(f"tokenizer: invalid piece or type at ID {tid}")
        if kind == 1:  # normal BPE piece, written using the GPT-2 byte alphabet
            if not piece or piece in vocab:
                raise ExportError(f"tokenizer: empty or duplicate BPE piece at ID {tid}")
            vocab[piece] = tid
            try:
                raw.append(bytes(u2b[ch] for ch in piece))
            except KeyError as e:
                raise ExportError(f"tokenizer: piece {tid} is outside the GPT-2 byte alphabet") from e
        elif kind in (3, 4):  # control or user-defined; literal UTF-8, not merge operands
            raw.append(piece.encode("utf-8"))
        elif kind == 5:  # unused vocabulary padding, as in the HF export
            raw.append(b"")
        else:
            raise ExportError(f"tokenizer: unsupported token type {kind} at ID {tid}")
    return pack_tokenizer_blob(vocab, merges, raw)


def pack_tokenizer_blob(vocab, merges, raw):
    """Pack four 64-byte aligned sections with offsets relative to tokenizer."""
    bits = 19
    slots = 1 << bits
    if len(merges) >= slots:
        raise ExportError("Too many merges for the BPE table")
    table = bytearray(struct.pack("<QII", 0, 0, 0xffffffff) * slots)
    for rank, merge in enumerate(merges):
        a, b = merge.split(" ")
        key = (vocab[a] << 32) | vocab[b]
        slot = ((key * 0x9E3779B97F4A7C15) & 0xffffffffffffffff) >> (64 - bits)
        for _ in range(128):
            old, _, priority = struct.unpack_from("<QII", table, 16 * slot)
            if priority == 0xffffffff:
                struct.pack_into("<QII", table, 16 * slot, key, vocab[a+b], rank)
                break
            if old == key:
                raise ExportError(f"Duplicate BPE merge {merge!r}")
            slot = (slot + 1) & (slots - 1)
        else:
            raise ExportError("BPE hash table probe limit exceeded")

    alphabet = bytes_to_unicode()
    byte_ids = struct.pack("<256I", *(vocab[alphabet[i]] for i in range(256)))
    offsets = [0]
    for token in raw:
        offsets.append(offsets[-1] + len(token))
    positions = struct.pack(f"<{len(offsets)}I", *offsets)
    blob = bytearray(64)
    for i, data in enumerate((byte_ids, positions, b"".join(raw), table)):
        struct.pack_into("<Q", blob, i*8, len(blob))
        blob.extend(data)
        blob.extend(bytes(-len(blob) % 64))
    return blob
