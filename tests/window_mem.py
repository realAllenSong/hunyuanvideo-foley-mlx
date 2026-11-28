import sys, time, subprocess; from pathlib import Path
import mlx.core as mx, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.sample import generate, load_model
f = np.load(sys.argv[1]); a = lambda k: mx.array(f[k]).astype(mx.bfloat16)
free = lambda: subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout.strip()
mx.set_cache_limit(512 << 20)
m = load_model(Path.home()/".cache/foley-mlx/xxl-q8")
print(f"loaded active {mx.get_active_memory()/1e9:.2f} cache {mx.get_cache_memory()/1e9:.2f} free {free()}%", flush=True)
for w in range(3):
    t0 = time.monotonic()
    def step(i):
        if i in (0, 1, 2, 24, 49):
            print(f"  win{w} step{i} active {mx.get_active_memory()/1e9:.2f} peak {mx.get_peak_memory()/1e9:.2f} cache {mx.get_cache_memory()/1e9:.2f} free {free()}%", flush=True)
    mx.reset_peak_memory()
    lat = generate(m, a("siglip"), a("sync"), a("text"), a("uncond"), float(f["audio_len"]), steps=50, seed=w, on_step=step)
    x = np.array(lat); del lat; mx.clear_cache()
    print(f"win{w} done {time.monotonic()-t0:.1f}s active {mx.get_active_memory()/1e9:.2f} cache {mx.get_cache_memory()/1e9:.2f}", flush=True)
