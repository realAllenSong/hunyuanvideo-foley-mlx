"""Flow-matching sampler (Euler, classifier-free guidance) matching upstream ``denoise_process``.

Upstream: sigmas = linspace(1, 0, steps + 1) (shift 1.0, reverse), t = sigma * 1000,
x <- x + v * (sigma_next - sigma), guidance v = v_u + g (v_c - v_u), latents in float32
after the first step (the initial noise is drawn in bfloat16).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

import mlx.core as mx
import mlx.nn as nn

from .model import FoleyConfig, HunyuanVideoFoley, quantize_predicate

AUDIO_FRAME_RATE = 50


def load_model(folder: str | Path, lazy: bool = False) -> HunyuanVideoFoley:
    """Load converted weights (bf16 or quantized). Weights are memory-mapped by MLX."""
    import yaml
    folder = Path(folder)
    cfg = FoleyConfig.from_yaml_dict(yaml.safe_load((folder / "config.yaml").read_text()))
    model = HunyuanVideoFoley(cfg)
    meta = json.loads((folder / "foley_mlx.json").read_text()) if (folder / "foley_mlx.json").exists() else {}
    if meta.get("bits"):
        g, b = meta["group_size"], meta["bits"]
        nn.quantize(model, group_size=g, bits=b, class_predicate=quantize_predicate(g))
    weights = []
    for f in sorted(folder.glob("model-*.safetensors")):
        weights.extend(mx.load(str(f)).items())
    model.load_weights(weights, strict=True)
    if not lazy:
        mx.eval(model.parameters())
    model.eval()
    return model


def sigmas(steps: int, shift: float = 1.0) -> list[float]:
    s = [1.0 - i / steps for i in range(steps + 1)]
    if shift != 1.0:
        s = [shift * x / (1 + (shift - 1) * x) for x in s]
    return s


def generate(model: HunyuanVideoFoley, clip_feat: mx.array, sync_feat: mx.array, text_feat: mx.array,
             uncond_text_feat: mx.array, seconds: float, steps: int = 50, guidance: float = 4.5,
             seed: Optional[int] = None, noise: Optional[mx.array] = None, shift: float = 1.0,
             on_step: Optional[Callable[[int], None]] = None, solver: str = "euler",
             cfg_until: float = 1.0) -> mx.array:
    """Returns the final latents [1, 128, T] (float32). Features have a leading batch of 1.

    ``solver``: "euler" (upstream) or "ab2" (2nd-order Adams-Bashforth on the velocity: the same one
    model call per step, reusing the previous velocity). ``cfg_until``: fraction of the steps that use
    classifier-free guidance; later steps run the conditional branch alone (half the work)."""
    length = int(seconds * AUDIO_FRAME_RATE)
    if noise is None:
        key = mx.random.key(seed if seed is not None else int(time.time()))
        noise = mx.random.normal((1, model.cfg.audio_vae_latent_dim, length), key=key)
    x = noise.astype(mx.bfloat16).astype(mx.float32)
    cfg_on = guidance is not None and guidance > 1.0
    clip_u = model.empty_clip(1, clip_feat.shape[1])
    sync_u = model.empty_sync(1, sync_feat.shape[1])
    clip_in = mx.concatenate([clip_u, clip_feat], 0)
    sync_in = mx.concatenate([sync_u, sync_feat], 0)
    text_in = mx.concatenate([uncond_text_feat, text_feat], 0)
    s = sigmas(steps, shift)
    last_cfg = int(round(steps * cfg_until)) if cfg_on else 0
    prev_v, prev_h = None, None
    for i in range(steps):
        if i < last_cfg:
            t = mx.full((2,), s[i] * 1000.0, dtype=mx.float32)
            v = model(mx.concatenate([x, x], 0), t, clip_in, text_in, sync_in)
            v = v[:1] + guidance * (v[1:] - v[:1])
        else:
            t = mx.full((1,), s[i] * 1000.0, dtype=mx.float32)
            v = model(x, t, clip_feat, text_feat, sync_feat)
        h = s[i + 1] - s[i]
        if solver == "ab2" and prev_v is not None:
            r = h / (2 * prev_h)
            x = x + h * ((1 + r) * v - r * prev_v)
        else:
            x = x + v * h
        prev_v, prev_h = v, h
        mx.eval(x, prev_v)
        if on_step:
            on_step(i)
    return x
