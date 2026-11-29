"""End-to-end pipeline: a video (and an optional prompt) in, 48 kHz audio out.

    from foley_mlx import FoleyPipeline
    pipe = FoleyPipeline.from_pretrained()            # mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit
    audio = pipe("clip.mp4", "footsteps on gravel")    # numpy float32, 48 kHz mono
    pipe.save(audio, "clip.wav", video="clip.mp4", mux_to="clip_with_sound.mp4")

Videos longer than 15 s (the longest clip the model was trained on) are generated in
overlapping windows and joined with an equal-power crossfade.
"""
from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Callable, Optional

import mlx.core as mx
import numpy as np

from . import features, sample
from .dac import DACDecoder, load_decoder

DEFAULT_REPO = "mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit"
MIRROR_REPO = "Oulasong/HunyuanVideo-Foley-XXL-mlx-8bit"     # same files, the port author's copy
SAMPLE_RATE = 48000
WINDOW_SECONDS = 15.0
OVERLAP_SECONDS = 1.0
FAST = {"solver": "ab2", "steps": 30, "cfg_until": 0.8}


def resolve(path_or_repo: str | Path) -> Path:
    """A local folder, or a Hugging Face repo id downloaded to the local cache."""
    p = Path(path_or_repo).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        return Path(snapshot_download(str(path_or_repo)))
    except RepositoryNotFoundError:
        if str(path_or_repo) != DEFAULT_REPO:
            raise
        return Path(snapshot_download(MIRROR_REPO))


def video_seconds(path: str) -> float:
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        if s.duration is not None and s.time_base is not None:
            return float(s.duration * s.time_base)
        if c.duration is not None:
            return c.duration / 1_000_000
    raise ValueError(f"cannot read the duration of {path}")


def windows(seconds: float) -> list[tuple[float, float]]:
    """(start, length) windows of at most 15 s covering ``seconds``, overlapping by 1 s."""
    if seconds <= WINDOW_SECONDS:
        return [(0.0, seconds)]
    n = math.ceil((seconds - OVERLAP_SECONDS) / (WINDOW_SECONDS - OVERLAP_SECONDS))
    length = (seconds + (n - 1) * OVERLAP_SECONDS) / n
    return [(round(k * (length - OVERLAP_SECONDS), 3), round(length, 3)) for k in range(n)]


def join(pieces: list[np.ndarray], starts: list[float], seconds: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Overlap-add mono pieces with an equal-power crossfade over each overlap."""
    total = int(round(seconds * sr))
    out = np.zeros(total, dtype=np.float32)
    fade = int(OVERLAP_SECONDS * sr)
    for k, (piece, start) in enumerate(zip(pieces, starts)):
        a = int(round(start * sr))
        piece = piece[: max(0, total - a)].astype(np.float32).copy()
        n = piece.shape[0]
        f = min(fade, n)
        if k > 0:
            piece[:f] *= np.sin(np.linspace(0, np.pi / 2, f, dtype=np.float32))
        if k < len(pieces) - 1:
            piece[n - f:] *= np.cos(np.linspace(0, np.pi / 2, f, dtype=np.float32))
        out[a:a + n] += piece
    return out


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """16-bit PCM mono WAV."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def mux(video: str | Path, audio: np.ndarray, out: str | Path, sr: int = SAMPLE_RATE) -> Path:
    """Write ``video``'s picture (copied, not re-encoded) with ``audio`` as AAC."""
    import av
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    audio = np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)
    with av.open(str(video)) as src, av.open(str(out), "w") as dst:
        v_in = src.streams.video[0]
        v_out = dst.add_stream_from_template(v_in) if hasattr(dst, "add_stream_from_template") \
            else dst.add_stream(template=v_in)
        a_out = dst.add_stream("aac", rate=sr, layout="mono")
        for packet in src.demux(v_in):
            if packet.dts is None:
                continue
            packet.stream = v_out
            dst.mux(packet)
        for i in range(0, len(audio), 1024):
            frame = av.AudioFrame.from_ndarray(audio[None, i:i + 1024], format="flt", layout="mono")
            frame.sample_rate, frame.pts = sr, i
            for packet in a_out.encode(frame):
                dst.mux(packet)
        for packet in a_out.encode(None):
            dst.mux(packet)
    return out


class FoleyPipeline:
    """The XXL generator, the DAC decoder and the three encoders, all on MLX."""

    def __init__(self, folder: Path, generator, decoder: DACDecoder, encoders: features.Encoders):
        self.folder, self.generator, self.decoder, self.encoders = folder, generator, decoder, encoders

    @classmethod
    def from_pretrained(cls, path_or_repo: str | Path = DEFAULT_REPO) -> "FoleyPipeline":
        folder = resolve(path_or_repo)
        return cls(folder, sample.load_model(folder), load_decoder(folder), features.Encoders.load(folder))

    def __call__(self, video: str | Path, prompt: str = "", *, start: float = 0.0,
                 duration: Optional[float] = None, steps: int = 50, guidance: float = 4.5, seed: int = 0,
                 solver: str = "euler", cfg_until: float = 1.0, fast: bool = False,
                 on_progress: Optional[Callable[[str], None]] = None) -> np.ndarray:
        """Audio for ``video`` from ``start`` for ``duration`` seconds (default: to the end)."""
        if fast:
            steps, solver, cfg_until = FAST["steps"], FAST["solver"], FAST["cfg_until"]
        video = str(Path(video).expanduser())
        total = duration if duration is not None else video_seconds(video) - start
        if total <= 0:
            raise ValueError("nothing to generate: the window is empty")
        spans = windows(total)
        pieces = []
        for k, (offset, length) in enumerate(spans):
            if on_progress:
                on_progress(f"window {k + 1}/{len(spans)}" if len(spans) > 1 else "generating")
            f = features.encode(self.encoders, video, start + offset, length, prompt, siglip_batch=4)
            mx.clear_cache()
            lat = sample.generate(self.generator, f["siglip"], f["sync"], f["text"], f["uncond"], f["audio_len"],
                                  steps=steps, guidance=guidance, seed=seed + k, solver=solver,
                                  cfg_until=cfg_until)
            audio = self.decoder.decode(lat)[0, 0]
            mx.eval(audio)
            pieces.append(np.asarray(audio)[: round(length * SAMPLE_RATE)])
            del f, lat, audio
            mx.clear_cache()
        out = join(pieces, [s for s, _ in spans], total)
        if not np.isfinite(out).all():
            raise RuntimeError("generation produced non-finite audio")
        return out

    @staticmethod
    def save(audio: np.ndarray, wav: Optional[str | Path] = None, *, video: Optional[str | Path] = None,
             mux_to: Optional[str | Path] = None) -> None:
        if wav is not None:
            write_wav(wav, audio)
        if mux_to is not None:
            if video is None:
                raise ValueError("mux_to needs the source video")
            mux(video, audio, mux_to)

