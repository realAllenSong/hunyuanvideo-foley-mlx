"""DAC decoder parity (float32): upstream torch on CPU vs MLX, on real weights; also writes the MLX weights."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.dac import DACDecoder, convert_state_dict  # noqa: E402
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from _paths import MODELS, THUNDERTALK_SRC  # noqa: E402
sys.path.insert(0, THUNDERTALK_SRC)
from thundertalk.core import foley_worker as fw  # noqa: E402
fw._prepare_imports()
import torch  # noqa: E402

out_dir = Path(sys.argv[1])
ck = torch.load(f"{MODELS}/hunyuanvideo-foley/vae_128d_48k.pth", map_location="cpu",
                weights_only=True, mmap=True)
w = convert_state_dict(ck["state_dict"])
dec = DACDecoder()
dec.load_weights(w, strict=True)
mx.save_safetensors(str(out_dir / "dac_decoder.safetensors"), dict(w))
ref = fw.load_decoder(fw_paths := {"weights": f"{MODELS}/hunyuanvideo-foley"}, torch.device("cpu"))
z = torch.randn(1, 128, 60)
with torch.no_grad():
    a = ref.decode(z).numpy()
b = np.array(dec(mx.array(z.numpy())))
print("dac shapes", a.shape, b.shape, "rel", float(np.linalg.norm(a - b) / np.linalg.norm(a)))
