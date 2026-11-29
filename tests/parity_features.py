"""All-MLX features vs the PyTorch encoders ThunderTalk uses (encoded earlier into an .npz by e2e_torch.py)."""
import resource, sys, time
from pathlib import Path
import mlx.core as mx, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.features import Encoders, encode  # noqa: E402
weights, video, prompt, ref_npz = sys.argv[1:5]
t = time.monotonic(); enc = Encoders.load(weights); load_s = time.monotonic() - t
mx.reset_peak_memory()
t = time.monotonic(); f = encode(enc, video, 0.0, 1e9, prompt); enc_s = time.monotonic() - t
print(f"load {load_s:.1f}s, encode {enc_s:.1f}s, MLX peak {mx.get_peak_memory()/1e9:.2f} GB, process max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.2f} GB")
r = np.load(ref_npz)
for k in ("siglip", "sync", "text", "uncond"):
    a, b = np.array(f[k]).astype(np.float32), r[k]
    print(f"{k:7s} {a.shape} vs torch {b.shape}: rel {np.linalg.norm(a - b) / np.linalg.norm(b):.2e}")
print("audio_len", f["audio_len"], "vs", float(r["audio_len"]))
