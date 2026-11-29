"""SigLIP2 vision: MLX vs transformers get_image_features (float32), real weights."""
import sys
from pathlib import Path
import mlx.core as mx, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import MODELS  # noqa: E402
from foley_mlx.siglip import SiglipVision, convert_state_dict, preprocess  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402
from transformers import AutoModel  # noqa: E402
W = f"{MODELS}/siglip2-base-patch16-512"
ref = AutoModel.from_pretrained(W).eval()
w = convert_state_dict(load_file(f"{W}/model.safetensors"))
m = SiglipVision(); m.load_weights(w, strict=True)
if len(sys.argv) > 1:
    mx.save_safetensors(str(Path(sys.argv[1]) / "siglip2_vision.safetensors"), dict(w))
rng = np.random.default_rng(0)
frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(3)]
x = np.stack([preprocess(f) for f in frames])                      # [B, 512, 512, 3]
with torch.no_grad():
    out = ref.get_image_features(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2))
    r = (out if torch.is_tensor(out) else out.pooler_output).numpy()
g = np.array(m(mx.array(x)))
print(f"pooled features {g.shape}: rel {np.linalg.norm(g - r) / np.linalg.norm(r):.2e}")
from torchvision import transforms                                    # the upstream preprocessing
from PIL import Image
up = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
t = up(Image.fromarray(frames[0])).permute(1, 2, 0).numpy()
print(f"preprocess vs torchvision: max abs {np.abs(t - x[0]).max():.2e}")
