"""Where one denoising step spends its time (q8, batch 2 = CFG), 10.67 s window."""
import sys, time; from pathlib import Path
import mlx.core as mx, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.sample import load_model
from foley_mlx import model as M
f = np.load(sys.argv[1]); w = sys.argv[2] if len(sys.argv) > 2 else "xxl-q8"
a = lambda k: mx.array(f[k]).astype(mx.bfloat16)
m = load_model(Path.home() / ".cache/foley-mlx" / w)
T = f["noise"].shape[-1]
x = mx.random.normal((2, 128, T)); t = mx.array([500.0, 500.0])
clip = mx.concatenate([m.empty_clip(1, a("siglip").shape[1]), a("siglip")]); sync = mx.concatenate([m.empty_sync(1, a("sync").shape[1]), a("sync")])
text = mx.concatenate([a("uncond"), a("text")])
def timeit(fn, n=6):
    mx.eval(fn()); t0 = time.monotonic()
    for _ in range(n): mx.eval(fn())
    return (time.monotonic() - t0) / n
full = timeit(lambda: m(x, t, clip, text, sync))
# inputs to the blocks
dt = mx.bfloat16; h = m.cfg.hidden_size
audio = mx.random.normal((2, T, h)).astype(dt); vcond = mx.random.normal((2, clip.shape[1], h)).astype(dt)
cond = mx.random.normal((2, text.shape[1], h)).astype(dt); vec = mx.random.normal((2, h)).astype(dt)
rope2 = m._rope(T * 2); rope1 = m._rope(T); vec3 = mx.random.normal((2, T, h)).astype(dt)
tb = m.triple_blocks[0]; sb = m.single_blocks[0]
t_tri = timeit(lambda: tb(audio, cond, vcond, vec, rope2, m._rope))
t_sgl = timeit(lambda: sb(audio, vec3, rope1))
nt, ns = len(m.triple_blocks), len(m.single_blocks)
print(f"{w} T={T}: full step {full:.3f}s | triple {t_tri*1000:.1f} ms x{nt} = {t_tri*nt:.3f}s | single {t_sgl*1000:.1f} ms x{ns} = {t_sgl*ns:.3f}s | rest {full - t_tri*nt - t_sgl*ns:.3f}s")
