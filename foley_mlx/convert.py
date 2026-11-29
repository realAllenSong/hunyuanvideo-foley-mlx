"""Convert the upstream PyTorch checkpoints to one MLX folder.

usage: python -m foley_mlx.convert <HunyuanVideo-Foley folder> <out dir> [--bits 8|4] [--group-size 64]
       [--siglip <google/siglip2-base-patch16-512 folder>] [--clap <laion/larger_clap_general folder>]

The HunyuanVideo-Foley folder holds hunyuanvideo_foley.pth (XXL: rename hunyuanvideo_foley_xxl.pth),
vae_128d_48k.pth, synchformer_state_dict.pth and config.yaml. SigLIP2 and CLAP are downloaded from
Hugging Face when no folder is given.

Without --bits the generator stays bfloat16 (identical values). With --bits its Linear and Conv1d
layers are quantized (affine, per-group), except the timestep embedder and final layer; norms,
embeddings and biases stay bfloat16. The encoders and the DAC decoder stay float32.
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


def convert(src: str | Path, out: str | Path, bits: int | None = 8, group_size: int = 64,
            siglip: str | Path | None = None, clap: str | Path | None = None) -> Path:
    """Generator, DAC decoder and the three encoders from the PyTorch checkpoints to an MLX folder.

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
    convert_encoders(src, tmp, siglip, clap)
    write_mlx_audio_config(tmp, bits, group_size)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


SIGLIP_REPO = "google/siglip2-base-patch16-512"
CLAP_REPO = "laion/larger_clap_general"
TOKENIZER_FILES = ("merges.txt", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")


def _hub(folder, repo: str, patterns: list[str]) -> Path:
    if folder is not None:
        return Path(folder)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, allow_patterns=patterns))


def convert_encoders(src: Path, out: Path, siglip=None, clap=None) -> None:
    """SigLIP2 vision tower, Synchformer visual encoder, CLAP text encoder (+ tokenizer), float32."""
    import torch
    from . import clap_text, siglip as siglip_mod, synchformer
    sd = torch.load(src / "synchformer_state_dict.pth", map_location="cpu", weights_only=True)
    mx.save_safetensors(str(out / "synchformer_visual.safetensors"), dict(synchformer.convert_state_dict(sd)))
    del sd
    from safetensors.numpy import load_file
    sig = _hub(siglip, SIGLIP_REPO, ["model.safetensors", "*.json"])
    mx.save_safetensors(str(out / "siglip2_vision.safetensors"),
                        dict(siglip_mod.convert_state_dict(load_file(str(sig / "model.safetensors")))))
    cl = _hub(clap, CLAP_REPO, ["pytorch_model.bin", "model.safetensors", "*.json", "*.txt"])
    if (cl / "model.safetensors").exists():
        from safetensors.torch import load_file as load_torch
        csd = load_torch(str(cl / "model.safetensors"))
    else:
        csd = torch.load(cl / "pytorch_model.bin", map_location="cpu", weights_only=True)
    mx.save_safetensors(str(out / "clap_text.safetensors"), dict(clap_text.convert_state_dict(csd)))
    tok = out / "clap_tokenizer"
    tok.mkdir(exist_ok=True)
    for f in TOKENIZER_FILES:
        if (cl / f).exists():
            shutil.copy(cl / f, tok / f)


def write_mlx_audio_config(out: Path, bits, group_size) -> None:
    """config.json in mlx-audio's format (model_type hunyuanvideo_foley), so the folder also loads with
    ``mlx_audio.v2a.load``."""
    import yaml
    from .model import FoleyConfig
    kw = yaml.safe_load((out / "config.yaml").read_text())["model_config"]["model_kwargs"]
    cfg = {"model_type": "hunyuanvideo_foley", "sample_rate": 48000,
           "generator": {f: kw[f] for f in FoleyConfig.__dataclass_fields__ if f in kw}}
    if bits:
        cfg["quantization"] = {"group_size": group_size, "bits": bits}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Convert HunyuanVideo-Foley to MLX")
    ap.add_argument("weights", help="folder with hunyuanvideo_foley.pth, vae_128d_48k.pth, synchformer_state_dict.pth, config.yaml")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=None, help="quantize the generator to 8 or 4 bits")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--siglip", help=f"local {SIGLIP_REPO} folder (default: download)")
    ap.add_argument("--clap", help=f"local {CLAP_REPO} folder (default: download)")
    a = ap.parse_args()
    print("wrote", convert(a.weights, a.out, a.bits, a.group_size, a.siglip, a.clap))


if __name__ == "__main__":
    main()
