"""Convert the PyTorch generator checkpoint to MLX safetensors shards.

usage: python -m foley_mlx.convert <weights dir with hunyuanvideo_foley.pth + config.yaml> <out dir>
       [--bits 8|4] [--group-size 64]

Without --bits the weights stay bfloat16 (identical values). With --bits the
Linear and Conv1d layers are quantized (affine, per-group); norms, embeddings
and biases stay bfloat16.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SHARD_BYTES = 1 << 30


def torch_to_mlx(name: str, t) -> mx.array:
    import torch
    a = t.detach().to(torch.float32).numpy() if t.is_floating_point() else t.detach().numpy()
    if a.ndim == 3:                       # Conv1d [out, in, k] -> [out, k*in] (see model.Conv1d)
        o, i, k = a.shape
        a = np.ascontiguousarray(a.transpose(0, 2, 1).reshape(o, k * i))
    arr = mx.array(a)
    return arr.astype(mx.bfloat16) if arr.dtype == mx.float32 else arr


def quantizable(name: str, arr: mx.array, group_size: int) -> bool:
    """Every 2-D ``*.weight`` here belongs to a Linear or Conv1d (stored as Linear)."""
    from .model import KEEP_FULL_PRECISION
    return name.endswith(".weight") and arr.ndim == 2 and arr.shape[-1] % group_size == 0 and arr.shape[0] > 1 \
        and not name.startswith(KEEP_FULL_PRECISION)


def convert_items(sd, bits, group_size):
    """Stream (name, array) pairs; with ``bits`` each Linear weight becomes weight/scales/biases
    exactly as ``nn.QuantizedLinear`` stores them."""
    for k, v in sd.items():
        arr = torch_to_mlx(k, v)
        if bits and quantizable(k, arr, group_size):
            wq, scales, biases = mx.quantize(arr, group_size=group_size, bits=bits)
            base = k[: -len(".weight")]
            yield f"{base}.weight", wq
            yield f"{base}.scales", scales
            yield f"{base}.biases", biases
        else:
            yield k, arr


def write_shards(items, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    shard, size, n, index = {}, 0, 0, {}

    def flush():
        nonlocal shard, size, n
        if shard:
            fname = f"model-{n:05d}.safetensors"
            mx.save_safetensors(str(out / fname), shard)
            index.update({k: fname for k in shard})
            shard, size, n = {}, 0, n + 1

    for k, v in items:
        mx.eval(v)
        shard[k] = v
        size += v.nbytes
        if size >= SHARD_BYTES:
            flush()
    flush()
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}, indent=0))


def convert(src: str | Path, out: str | Path, bits: int | None = 8, group_size: int = 64) -> Path:
    """Generator (+ the DAC decoder) from the PyTorch checkpoint folder to an MLX folder.

    Streams one tensor at a time (peak a few hundred MB beyond one shard) and
    writes into ``<out>.partial`` first, renaming only when everything is there."""
    import torch
    from .dac import convert_state_dict
    src, out = Path(src), Path(out)
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    sd = torch.load(src / "hunyuanvideo_foley.pth", map_location="cpu", weights_only=True, mmap=True)
    write_shards(convert_items(sd, bits, group_size), tmp)
    del sd
    vae = torch.load(src / "vae_128d_48k.pth", map_location="cpu", weights_only=True, mmap=True)
    mx.save_safetensors(str(tmp / "dac_decoder.safetensors"), dict(convert_state_dict(vae["state_dict"])))
    meta = {"source": "tencent/HunyuanVideo-Foley", "bits": bits, "group_size": group_size if bits else None,
            "format": 1}
    (tmp / "foley_mlx.json").write_text(json.dumps(meta))
    shutil.copy(src / "config.yaml", tmp / "config.yaml")
    for f in ("LICENSE", "NOTICE"):
        if (src / f).exists():
            shutil.copy(src / f, tmp / f)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=64)
    a = ap.parse_args()
    print("wrote", convert(a.weights, a.out, a.bits, a.group_size))


if __name__ == "__main__":
    main()
