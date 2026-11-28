"""CLAP text encoder: MLX vs transformers (float32), real weights, padded batch like Foley's."""
import sys
from pathlib import Path
import mlx.core as mx, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import MODELS  # noqa: E402
from foley_mlx.clap_text import ClapTextEncoder, convert_state_dict  # noqa: E402
from transformers import AutoTokenizer, ClapTextModelWithProjection  # noqa: E402
W = f"{MODELS}/larger-clap-general"
tok = AutoTokenizer.from_pretrained(W)
ref = ClapTextModelWithProjection.from_pretrained(W).eval()
sd = torch.load(f"{W}/pytorch_model.bin", map_location="cpu", weights_only=True)
m = ClapTextEncoder(); w = convert_state_dict(sd); m.load_weights(w, strict=True)
out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if out_dir:
    mx.save_safetensors(str(out_dir / "clap_text.safetensors"), dict(w))
for texts in (["noisy, harsh", "The crackling of the fire, the whooshing of the flames, and the occasional crisp popping of charred leaves filled the forest."],
              ["noisy, harsh", "A person walks on frozen ice"]):
    t = tok(texts, padding=True, return_tensors="pt")
    with torch.no_grad():
        r = ref(**t, output_hidden_states=True, return_dict=True).last_hidden_state.numpy()
    g = np.array(m(mx.array(t["input_ids"].numpy()), mx.array(t["attention_mask"].numpy())))
    keep = t["attention_mask"].numpy().astype(bool)
    print(f"tokens {t['input_ids'].shape}: rel (all) {np.linalg.norm(g - r) / np.linalg.norm(r):.2e}  rel (real tokens) {np.linalg.norm((g - r)[keep]) / np.linalg.norm(r[keep]):.2e}")
