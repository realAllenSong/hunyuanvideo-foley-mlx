"""Sampler variants on 4 clips x 2 seeds -> wav + mp4 + timings (scored separately)."""
import json, subprocess, sys, time
from pathlib import Path
import mlx.core as mx, numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.dac import load_decoder
from foley_mlx.sample import generate, load_model
from _paths import TEST_OUT as M  # noqa: E402
M.mkdir(parents=True, exist_ok=True); OUT = M / "solvers"; OUT.mkdir(exist_ok=True)
C = Path.home() / "Library/Caches/ThunderTalk-bench/foley-clips/examples"
CLIPS = {"1": "f1-new", "5": "f5", "6": "f6", "8": "f8"}
VARIANTS = [("euler50", "euler", 50, 1.0), ("ab2-30", "ab2", 30, 1.0), ("ab2-25", "ab2", 25, 1.0),
            ("ab2-20", "ab2", 20, 1.0), ("euler50-cfg80", "euler", 50, 0.8), ("ab2-30-cfg80", "ab2", 30, 0.8)]
mx.set_cache_limit(512 << 20)
model = load_model(Path.home() / ".cache/foley-mlx/xxl-q8"); dec = load_decoder(Path.home() / ".cache/foley-mlx/xxl-q8")
times = json.loads((OUT / "times.json").read_text()) if (OUT / "times.json").exists() else {}
for clip, feat in CLIPS.items():
    f = np.load(M / "mlx" / f"{feat}.npz"); a = lambda k: mx.array(f[k]).astype(mx.bfloat16)
    secs = float(f["audio_len"])
    for seed in (0, 1):
        noise = mx.random.normal((1, 128, int(secs * 50)), key=mx.random.key(seed))
        for tag, solver, steps, cfg in VARIANTS:
            name = f"{clip}-s{seed}-{tag}"
            if (OUT / f"{name}.mp4").exists():
                continue
            t = time.monotonic()
            lat = generate(model, a("siglip"), a("sync"), a("text"), a("uncond"), secs, steps=steps, noise=noise,
                           solver=solver, cfg_until=cfg)
            times[name] = round(time.monotonic() - t, 2)
            np.save(OUT / f"{name}.npy", np.array(lat))
            audio = np.array(dec(lat))[0, 0][: int(round(secs * 48000))]
            sf.write(OUT / f"{name}.wav", np.clip(audio, -1, 1), 48000)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(C / f"{clip}_video.mp4"), "-i", str(OUT / f"{name}.wav"),
                            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-ac", "2", "-shortest",
                            str(OUT / f"{name}.mp4")], check=True)
            (OUT / "times.json").write_text(json.dumps(times, indent=1))
            print(name, times[name], "s", flush=True)
            mx.clear_cache()
