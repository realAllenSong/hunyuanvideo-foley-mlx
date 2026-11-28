"""latents .npy -> 48 kHz .wav with the MLX DAC decoder. usage: decode_mlx.py <dac folder> <seconds> <out.wav> <lat.npy>..."""
import sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx.dac import load_decoder  # noqa: E402
folder, seconds, out_dir, *lats = sys.argv[1:]
dec = load_decoder(folder)
for lat in lats:
    t = time.monotonic()
    a = np.array(dec(mx.array(np.load(lat))))[0, 0][: int(round(float(seconds) * 48000))]
    out = Path(out_dir) / (Path(lat).stem + ".wav")
    sf.write(out, np.clip(a, -1, 1), 48000)
    print(out.name, f"{time.monotonic() - t:.1f}s", flush=True)
print("peak_gb", round(mx.get_peak_memory() / 1e9, 2))
