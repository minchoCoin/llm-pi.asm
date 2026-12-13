"""Index an unchanged Qwen3 GGUF and generate read-only kernel data."""
import math
import struct
import sys
import zlib
from pathlib import Path

from gguf_reader import GGUFReader, qwen3_tokenizer, uniform_head_count

BUILD = Path("build")
CONTEXT = 8192
# Columns first, in the order consumed by the Layer struct in qwen.c.
LAYER_TENSORS = {
    "attn_norm": (1024,), "attn_q_norm": (128,), "attn_k_norm": (128,),
    "ffn_norm": (1024,), "attn_q": (1024, 2048), "attn_k": (1024, 1024),
    "attn_v": (1024, 1024), "attn_output": (2048, 1024),
    "ffn_gate": (1024, 3072), "ffn_up": (1024, 3072), "ffn_down": (3072, 1024),
}


def validate(g):
    expected = {
        "general.architecture": "qwen3", "general.type": "model",
        "split.count": 1, "split.no": 0,
        "qwen3.embedding_length": 1024, "qwen3.feed_forward_length": 3072,
        "qwen3.block_count": 28, "qwen3.attention.key_length": 128,
        "qwen3.attention.value_length": 128, "qwen3.rope.dimension_count": 128,
        "qwen3.rope.freq_base": 1000000.0, "qwen3.rope.scaling.type": "none",
        "qwen3.rope.scale_linear": 1.0, "qwen3.attention.sliding_window": 0,
        "qwen3.expert_count": 0, "prism.hadamard": False,
    }
    for key, value in expected.items():
        if g.metadata.get(key, value) != value:
            raise ValueError(f"Expected {key} = {value}")
    if (g.field("general.architecture", str) != "qwen3"
            or uniform_head_count(g, "qwen3.attention.head_count", 28) != 16
            or uniform_head_count(g, "qwen3.attention.head_count_kv", 28) != 8
            or len(g.field("tokenizer.ggml.tokens", list)) != 151936
            or g.field("qwen3.context_length", int) < CONTEXT
            or not math.isclose(g.field("qwen3.attention.layer_norm_rms_epsilon", float),
                                1e-6, rel_tol=1e-6)):
        raise ValueError("Expected stock Qwen3-0.6B architecture and tokenizer")
    if g.size > 512 * 1024**2:
        raise ValueError("Model exceeds the 512 MiB boot window")


def index(file):
    g = GGUFReader(file)
    validate(g)
    regions = []

    def describe(name, dims):
        t = g.tensors.get(name)
        if not t or t.dims != dims:
            raise ValueError(f"Missing or misshapen tensor {name}")
        start = g.data_start + t.offset
        if len(t.dims) == 1 and t.ggml_type == 0:
            length = t.dims[0] * 4
            desc = str(start)
        elif len(t.dims) == 2 and t.ggml_type in (12, 14):
            cols, rows = t.dims
            stride = cols // 256 * (144 if t.ggml_type == 12 else 210)
            length = stride * rows
            desc = f"{{{start}, {stride}, {t.ggml_type}}}"
        else:
            raise ValueError(f"{name}: unsupported GGML type {t.ggml_type}")
        if start + length > g.size:
            raise ValueError(f"Truncated tensor {name}")
        regions.append((start, start + length))
        return desc

    emb = describe("token_embd.weight", (1024, 151936))
    output = describe("output.weight", (1024, 151936)) if "output.weight" in g.tensors else emb
    norm = describe("output_norm.weight", (1024,))
    layers = []
    for layer in range(28):
        fields = [describe(f"blk.{layer}.{name}.weight", dims)
                  for name, dims in LAYER_TENSORS.items()]
        layers.append("    {" + ", ".join(fields) + "},\n")
    regions.sort()
    if any(a[1] > b[0] for a, b in zip(regions, regions[1:])):
        raise ValueError("Overlapping GGUF tensors")
    if not any(t.ggml_type == 12 for t in g.tensors.values()):
        raise ValueError("Expected Q4_K weights")
    (BUILD / "tokenizer.bin").write_bytes(qwen3_tokenizer(g))
    file.seek(0)
    crc = 0
    while chunk := file.read(1 << 20):
        crc = zlib.crc32(chunk, crc)
    return (f"_Static_assert(CTX == {CONTEXT}, \"RoPE context mismatch\");\n"
            f"#define MODEL_SIZE {g.size}u\n#define MODEL_CRC 0x{crc:08x}u\n"
            f"static const Matrix embedding = {emb}, output = {output};\n"
            f"static const unsigned final_norm = {norm};\n"
            "static const Layer layers[LAYERS] = {\n" + "".join(layers) + "};\n")


def write_rope():
    with (BUILD / "rope.bin").open("wb") as out:
        for pos in range(CONTEXT):
            for i in range(64):
                angle = pos * 1e6 ** (-i / 64)
                out.write(struct.pack("<ff", math.cos(angle), math.sin(angle)))


if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True)
    with open(sys.argv[1], "rb") as file:
        metadata = index(file)
    write_rope()
    (BUILD / "model.h").write_text(metadata)
