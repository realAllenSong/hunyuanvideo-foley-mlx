"""MLX run on the same features and noise as e2e_torch.py.

usage: e2e_mlx.py <weights folder> <features.npz> <out.npy> [--steps 50]
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.sample import generate, load_model  # noqa: E402


def main():
    folder, feat, out = sys.argv[1:4]
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 50
    f = np.load(feat)
    t0 = time.monotonic()
    model = load_model(folder)
    load_s = time.monotonic() - t0
    load_peak = mx.get_peak_memory() / 1e9
    mx.reset_peak_memory()
    a = lambda k: mx.array(f[k]).astype(mx.bfloat16)
    t0 = time.monotonic()
    lat = generate(model, a("siglip"), a("sync"), a("text"), a("uncond"), float(f["audio_len"]), steps=steps,
                   noise=mx.array(f["noise"]))
    gen_s = time.monotonic() - t0
    np.save(out, np.array(lat))
    print(json.dumps({"engine": "mlx", "weights": Path(folder).name, "steps": steps, "load_s": round(load_s, 1),
                      "generate_s": round(gen_s, 1), "per_step_s": round(gen_s / steps, 3),
                      "load_peak_gb": round(load_peak, 2), "generate_peak_gb": round(mx.get_peak_memory() / 1e9, 2)}))


if __name__ == "__main__":
    main()
