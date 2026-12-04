#!/usr/bin/env python3
"""The toy checkpoint in the layout of mlx-lm's Qwen4 builds, for the engine's tests.

Dev-only (PLAN.md 6: tools/ is never required to build, test, or run).
Python standard library only.

Rewrites tests/fixtures/flashnext-tiny-mlx (mlx-vlm's layout) into the layout
of mlx-community/Qwen4-35B-A3B-4bit, which mlx-lm writes.  The weights are the
same values, so the oracle of the source fixture holds for the result.

    python3 tools/qwen4_mlx_toy.py tests/fixtures/flashnext-tiny-mlx tests/fixtures/qwen4-tiny-mlx

The differences between the two layouts, each as mlx-lm's
qwen4_exp/checkpoint.py sanitize() makes it:

  1. Names.  `language_model.model.*` becomes `model.*`,
     `language_model.lm_head.*` becomes `lm_head.*` and `vision_tower.*`
     becomes `model.vision_tower.*`.
  2. Injection weights.  `block_inject_weight` is appended to
     `input_mix_weight_down` as its last hc_count rows.
  3. Engram table.  The equal row shards `ngram_embedding.shards.N` become
     one table per head, `ngram_embedding.H`, with no padding rows.
  4. Gains.  The (1 + w) RMSNorm gains are stored with the 1 added.
  5. Hash constants.  The I64 buffers of the n-gram hash are dropped.
  6. Config.  model_type is qwen4_moe, and text_config.model_type is
     qwen4_moe_text.
"""
import json
import os
import shutil
import struct
import sys

FOLD_ONE = ("q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
            "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight")
NGRAM_CONSTANTS = ("ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
                   "ple_embedding.ngram_heads_offsets")


def read_safetensors(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        out[name] = (t["dtype"], list(t["shape"]), data[a:b])
    return out


def write_safetensors(path, tensors):
    # U32 first: every other dtype here has an even size, so the packed words
    # stay on 4-byte offsets once the header is padded to 8.
    names = sorted(tensors, key=lambda k: (tensors[k][0] != "U32", k))
    header, offset = {"__metadata__": {"format": "mlx"}}, 0
    for k in names:
        dtype, shape, data = tensors[k]
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for k in names:
            f.write(tensors[k][2])


def bf16_plus_one(data):
    """Each BF16 value plus 1, rounded as the engine rounds (qw_f32_to_bf16_c)."""
    out = bytearray()
    for (h,) in struct.iter_unpack("<H", data):
        (v,) = struct.unpack("<f", struct.pack("<I", h << 16))
        (u,) = struct.unpack("<I", struct.pack("<f", v + 1.0))
        out += struct.pack("<H", ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
    return bytes(out)


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def head_sizes(text):
    """Head h's vocabulary: the (h+1)-th prime from ngram_vocab_size_base."""
    sizes, p = [], text["ngram_vocab_size_base"] - 1
    for _ in range((text["ngram_size"] - 1) * text["heads_per_ngram"]):
        p += 1
        while not is_prime(p):
            p += 1
        sizes.append(p)
    return sizes


def flat_name(k):
    if k.startswith("language_model."):
        return k[len("language_model."):]
    if k.startswith("vision_tower."):
        return "model." + k
    return k


def main():
    src, dst = sys.argv[1], sys.argv[2]
    config = json.load(open(os.path.join(src, "config.json")))
    text = config["text_config"]
    weights = read_safetensors(os.path.join(src, "model.safetensors"))

    out = {}
    for k, (dtype, shape, data) in weights.items():
        if k.endswith(NGRAM_CONSTANTS):
            continue
        if k.endswith(FOLD_ONE):
            assert dtype == "BF16", k
            data = bf16_plus_one(data)
        out[flat_name(k)] = (dtype, shape, data)

    # 2. The injection rows go after the mix-down's own.
    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        for part in ("weight", "scales", "biases"):
            d_dtype, d_shape, d_data = out[p + "input_mix_weight_down." + part]
            i_dtype, i_shape, i_data = out.pop(p + "block_inject_weight." + part)
            assert d_dtype == i_dtype and d_shape[1:] == i_shape[1:], (k, part)
            out[p + "input_mix_weight_down." + part] = (
                d_dtype, [d_shape[0] + i_shape[0]] + d_shape[1:], d_data + i_data)

    # 3. One engram table per head.
    sizes = head_sizes(text)
    for k in [k for k in out if k.endswith("ngram_embedding.shards.0.weight")]:
        p = k[: -len("shards.0.weight")]
        n = sum(q.startswith(p + "shards.") and q.endswith(".weight") for q in out)
        for part in ("weight", "scales", "biases"):
            shards = [out.pop(f"{p}shards.{i}.{part}") for i in range(n)]
            dtype, cols = shards[0][0], shards[0][1][1]
            row = len(shards[0][2]) // shards[0][1][0]
            table = b"".join(s[2] for s in shards)
            start = 0
            for h, size in enumerate(sizes):
                out[f"{p}{h}.{part}"] = (dtype, [size, cols], table[start * row:(start + size) * row])
                start += size
            assert start * row <= len(table), "the shards hold fewer rows than the heads need"

    config["model_type"] = "qwen4_moe"
    config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    text["model_type"] = "qwen4_moe_text"
    for key in ("quantization", "quantization_config"):
        if key in config:
            config[key] = {flat_name(k): v for k, v in config[key].items()
                           if "block_inject_weight" not in k and ".shards." not in k}

    os.makedirs(dst, exist_ok=True)
    write_safetensors(os.path.join(dst, "model.safetensors"), out)
    json.dump(config, open(os.path.join(dst, "config.json"), "w"), indent=4)
    index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in sorted(out)}}
    json.dump(index, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=4)
    shutil.copy(os.path.join(src, "tokenizer.json"), os.path.join(dst, "tokenizer.json"))
    print(f"{dst}: {len(out)} tensors, heads {sizes[0]}..{sizes[-1]}")


if __name__ == "__main__":
    main()
