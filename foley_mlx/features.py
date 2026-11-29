"""Video and prompt features for HunyuanVideo-Foley, all on MLX (no PyTorch).

Frame sampling and preprocessing reproduce the upstream code: SigLIP2 frames at 8 fps resized to
512×512 (bilinear), Synchformer frames at 25 fps resized so the short side is 224 (bicubic with
antialias) and centre-cropped with torchvision's rounding, both normalised to [-1, 1]. Frames are
preprocessed as they are decoded, so raw video frames are never held in memory."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np

from . import clap_text, siglip, synchformer

SIGLIP_FPS, SYNC_FPS = 8, 25
NEGATIVE_PROMPT = "noisy, harsh"           # upstream DEFAULT_NEGATIVE_PROMPT
TEXT_LENGTH = 77


def sync_preprocess(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB -> [224, 224, 3] float32 in [-1, 1], as v2.Resize(224, BICUBIC) + CenterCrop(224)."""
    from PIL import Image
    h, w = rgb.shape[:2]
    nh, nw = (224, int(224 * w / h)) if h <= w else (int(224 * h / w), 224)
    im = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC), dtype=np.float32)
    t, l = int(round((nh - 224) / 2.0)), int(round((nw - 224) / 2.0))
    return (im[t:t + 224, l:l + 224] / 255.0 - 0.5) / 0.5


def frames(path: str, fps: float, start: float, length: float, transform) -> np.ndarray:
    """Frames at ``fps`` in [start, start+length), each passed through ``transform`` once."""
    import av
    out, step, next_t, end = [], 1.0 / fps, start, start + length
    with av.open(path) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        if start > 0:
            c.seek(int(start / stream.time_base), stream=stream, backward=True, any_frame=False)
        for frame in c.decode(stream):
            t = frame.time
            if t is None or t < 0:
                continue
            if t >= end:
                break
            item = None
            while t >= next_t and next_t < end:
                if next_t >= start - 1e-6:
                    if item is None:
                        item = transform(frame.to_ndarray(format="rgb24"))
                    out.append(item)
                next_t += step
    if not out:
        raise ValueError("no frames in window")
    return np.stack(out)


def frames_two_rates(path: str, start: float, length: float, workers: int = 6):
    """One decode pass for both streams: SigLIP frames (8 fps) and Synchformer frames (25 fps),
    sampled exactly as ``frames`` would sample each, preprocessed in a thread pool (PIL releases
    the GIL while resizing). Returns (siglip [T8, 512, 512, 3], sync [T25, 224, 224, 3])."""
    import av
    from concurrent.futures import ThreadPoolExecutor
    end = start + length
    plans = {"sig": [start, 1.0 / SIGLIP_FPS, [], siglip.preprocess], "syn": [start, 1.0 / SYNC_FPS, [], sync_preprocess]}
    with ThreadPoolExecutor(workers) as pool, av.open(path) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        if start > 0:
            c.seek(int(start / stream.time_base), stream=stream, backward=True, any_frame=False)
        for frame in c.decode(stream):
            t = frame.time
            if t is None or t < 0:
                continue
            if t >= end:
                break
            rgb = None
            for plan in plans.values():
                fut = None
                while t >= plan[0] and plan[0] < end:
                    if plan[0] >= start - 1e-6:
                        if rgb is None:
                            rgb = frame.to_ndarray(format="rgb24")
                        if fut is None:
                            fut = pool.submit(plan[3], rgb)
                        plan[2].append(fut)
                    plan[0] += plan[1]
        sig = [f.result() for f in plans["sig"][2]]
        syn = [f.result() for f in plans["syn"][2]]
    if not sig or not syn:
        raise ValueError("no frames in window")
    return np.stack(sig), np.stack(syn)


@dataclass
class Encoders:
    siglip: siglip.SiglipVision
    sync: synchformer.SyncVisual
    clap: clap_text.ClapTextEncoder
    tokenizer: object

    @classmethod
    def load(cls, folder: str | Path, tokenizer_folder: Optional[str | Path] = None,
             dtype=mx.bfloat16) -> "Encoders":
        """``dtype``: the vision towers' compute type (bf16 by default, as upstream's autocast);
        the text encoder stays float32 (it runs once per window)."""
        from transformers import AutoTokenizer
        folder = Path(folder)
        sig, syn = siglip.load(folder), synchformer.load(folder)
        if dtype != mx.float32:                    # SigLIP stays float32: upstream runs it in float32
            syn.set_dtype(dtype)
            mx.eval(syn.parameters())
        enc = cls(sig, syn, clap_text.load(folder),
                  AutoTokenizer.from_pretrained(str(tokenizer_folder or folder / "clap_tokenizer")))
        enc.dtype = dtype
        return enc


def _batched(fn, x: np.ndarray, batch: int, dtype=mx.float32) -> mx.array:
    outs = []
    for i in range(0, len(x), batch):
        y = fn(mx.array(x[i:i + batch]).astype(dtype)).astype(mx.float32)
        mx.eval(y)
        outs.append(y)
    return mx.concatenate(outs, axis=0)


def encode(enc: Encoders, path: str, start: float, length: float, prompt: str,
           siglip_batch: int = 8, sync_batch: int = 2) -> dict:
    """Features for one window: siglip [1, T8, 768], sync [1, S*8, 768], text / uncond [1, L, 768],
    and the audio length in seconds (as upstream: Synchformer frames / 25)."""
    sig, syn = frames_two_rates(path, start, length)
    dt = getattr(enc, "dtype", mx.float32)
    siglip_feat = _batched(enc.siglip, sig, siglip_batch)[None]
    sync_feat = _batched(enc.sync, synchformer.segments(syn), sync_batch, dt).reshape(1, -1, 768)
    tok = enc.tokenizer([NEGATIVE_PROMPT, prompt], padding=True, return_tensors="np")
    hidden = enc.clap(mx.array(tok["input_ids"]), mx.array(tok["attention_mask"]))[:, :TEXT_LENGTH]
    mx.eval(siglip_feat, sync_feat, hidden)
    return {"siglip": siglip_feat, "sync": sync_feat, "text": hidden[1:], "uncond": hidden[:1],
            "audio_len": len(syn) / SYNC_FPS}
