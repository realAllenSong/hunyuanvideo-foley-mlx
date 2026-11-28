import sys; from pathlib import Path
import mlx.core as mx, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.sample import load_model
f = np.load(sys.argv[1]); C = Path.home()/".cache/foley-mlx"
a = lambda k: mx.array(f[k]).astype(mx.bfloat16)
x = mx.array(f["noise"]); t = mx.array([980.0])
outs = {}
for w in ("bf16", "q8"):
    m = load_model(C/f"xxl-{w}")
    if w == "q8":
        import mlx.nn as nn
        kinds = {}
        for name, mod in m.named_modules():
            kinds[type(mod).__name__] = kinds.get(type(mod).__name__, 0) + 1
        print({k: v for k, v in kinds.items() if "Linear" in k or "Conv" in k})
    outs[w] = np.array(m(x, t, a("siglip"), a("text"), a("sync")))
    del m; mx.clear_cache()
r = outs["q8"] - outs["bf16"]
print("one forward: q8 vs bf16 rel", np.linalg.norm(r) / np.linalg.norm(outs["bf16"]))
