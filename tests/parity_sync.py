"""Synchformer visual features: MLX vs upstream PyTorch (float32), real weights."""
import sys
from pathlib import Path
import mlx.core as mx, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import MODELS, THUNDERTALK_SRC  # noqa: E402
from foley_mlx.synchformer import SyncVisual, convert_state_dict  # noqa: E402
sys.path.insert(0, THUNDERTALK_SRC)
from thundertalk.core import foley_worker as fw  # noqa: E402
fw._prepare_imports()
from hunyuanvideo_foley.models.synchformer import Synchformer  # noqa: E402
sd = torch.load(f"{MODELS}/hunyuanvideo-foley/synchformer_state_dict.pth", map_location="cpu", weights_only=True)
ref = Synchformer().eval(); ref.load_state_dict(sd)
w = convert_state_dict(sd)
m = SyncVisual(); m.load_weights(w, strict=True)
if len(sys.argv) > 1:
    mx.save_safetensors(str(Path(sys.argv[1]) / "synchformer_visual.safetensors"), dict(w))
x = torch.randn(3, 16, 3, 224, 224)                                      # 3 segments, [S, T, C, H, W]
with torch.no_grad():
    r = ref(x.unsqueeze(1)).numpy()[:, 0]                               # upstream call: [(b s), 1, t, c, h, w]
g = np.array(m(mx.array(x.permute(0, 1, 3, 4, 2).numpy())))
print(f"sync features {g.shape}: rel {np.linalg.norm(g - r) / np.linalg.norm(r):.2e}")
