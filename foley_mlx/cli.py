"""foley-mlx: generate the soundtrack for a video on Apple silicon.

    foley-mlx clip.mp4                                   # writes clip.foley.wav and clip.foley.mp4
    foley-mlx clip.mp4 -p "footsteps on gravel" --fast
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .pipeline import DEFAULT_REPO, FoleyPipeline


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="foley-mlx", description="Generate sound effects (foley) for a video with "
                                 "HunyuanVideo-Foley XXL on MLX.")
    ap.add_argument("video", help="input video")
    ap.add_argument("-p", "--prompt", default="", help="what the sound should be (optional)")
    ap.add_argument("-o", "--output", help="output .wav (default: <video>.foley.wav)")
    ap.add_argument("--mux", help="output video with the new soundtrack (default: <video>.foley.mp4)")
    ap.add_argument("--no-mux", action="store_true", help="write the audio only")
    ap.add_argument("--model", default=DEFAULT_REPO, help=f"local folder or Hugging Face repo (default {DEFAULT_REPO})")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--duration", type=float, help="seconds to generate (default: to the end)")
    ap.add_argument("--steps", type=int, default=50, help="sampling steps (default 50)")
    ap.add_argument("--guidance", type=float, default=4.5, help="classifier-free guidance (default 4.5)")
    ap.add_argument("--solver", choices=("euler", "ab2"), default="euler")
    ap.add_argument("--cfg-until", type=float, default=1.0, help="fraction of steps with guidance")
    ap.add_argument("--fast", action="store_true", help="AB2, 30 steps, guidance on 80%%: about half the time")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    video = Path(a.video).expanduser()
    if not video.is_file():
        print(f"foley-mlx: no such file: {video}", file=sys.stderr)
        return 2
    stem = video.with_suffix("")
    wav = Path(a.output) if a.output else Path(f"{stem}.foley.wav")
    mux_to = None if a.no_mux else Path(a.mux) if a.mux else Path(f"{stem}.foley.mp4")
    t0 = time.perf_counter()
    print(f"loading {a.model} ...", file=sys.stderr)
    pipe = FoleyPipeline.from_pretrained(a.model)
    t1 = time.perf_counter()
    audio = pipe(video, a.prompt, start=a.start, duration=a.duration, steps=a.steps, guidance=a.guidance,
                 seed=a.seed, solver=a.solver, cfg_until=a.cfg_until, fast=a.fast,
                 on_progress=lambda s: print(s, file=sys.stderr))
    pipe.save(audio, wav, video=video, mux_to=mux_to)
    t2 = time.perf_counter()
    import mlx.core as mx
    print(f"wrote {wav}" + (f" and {mux_to}" if mux_to else ""), file=sys.stderr)
    print(f"{len(audio) / 48000:.1f} s of audio in {t2 - t1:.1f} s (load {t1 - t0:.1f} s), "
          f"peak memory {mx.get_peak_memory() / 1e9:.1f} GB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
