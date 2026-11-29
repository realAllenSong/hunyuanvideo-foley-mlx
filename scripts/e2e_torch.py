"""Reference run with the upstream PyTorch code (via ThunderTalk's worker helpers).

encode : video + prompt -> features.npz (SigLIP2, Synchformer, CLAP) and a fixed noise tensor
denoise: features.npz -> latents_torch.npy with the PyTorch generator on MPS (same noise)
decode : latents .npy -> .wav with the DAC VAE

usage: e2e_torch.py encode <video> <prompt> <out.npz> [--seed 0]
       e2e_torch.py denoise <features.npz> <out.npy> [--steps 50]
       e2e_torch.py decode <latents.npy> <seconds> <out.wav>
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from _paths import MODELS, THUNDERTALK_SRC  # noqa: E402
sys.path.insert(0, THUNDERTALK_SRC)
from thundertalk.core import foley_worker as fw  # noqa: E402

fw._prepare_imports()
import torch  # noqa: E402

W = MODELS
PATHS = {"weights": f"{W}/hunyuanvideo-foley", "siglip2": f"{W}/siglip2-base-patch16-512",
         "clap": f"{W}/larger-clap-general"}


def encode(video, prompt, out, seed=0):
    dev = fw._device()
    enc, cfg = fw.load_feature_models(PATHS, dev)
    secs = fw.video_seconds(video)
    visual, texts, audio_len = fw.encode_window(video, 0.0, secs, prompt, enc, cfg)
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(1, 128, int(audio_len * 50), generator=g)
    np.savez(out, siglip=visual.siglip2_feat.float().cpu().numpy(), sync=visual.syncformer_feat.float().cpu().numpy(),
             text=texts.text_feat.float().cpu().numpy(), uncond=texts.uncond_text_feat.float().cpu().numpy(),
             audio_len=audio_len, noise=noise.numpy())
    print("features", {k: v.shape for k, v in np.load(out).items()})


def denoise(feat, out, steps=50):
    from hunyuanvideo_foley.utils import model_utils as mu
    from hunyuanvideo_foley.utils.config_utils import AttributeDict, load_yaml
    f = np.load(feat)
    dev = fw._device()
    cfg = load_yaml(f"{PATHS['weights']}/config.yaml")
    t0 = time.monotonic()
    gen = fw.load_foley_model(PATHS, cfg, dev)
    load_s = time.monotonic() - t0
    noise = torch.from_numpy(f["noise"])
    mu.prepare_latents = lambda *a, **k: noise.to(device=dev, dtype=torch.bfloat16)
    visual = AttributeDict({"siglip2_feat": torch.from_numpy(f["siglip"]).to(dev, torch.bfloat16),
                            "syncformer_feat": torch.from_numpy(f["sync"]).to(dev, torch.bfloat16)})
    texts = AttributeDict({"text_feat": torch.from_numpy(f["text"]).to(dev, torch.bfloat16),
                           "uncond_text_feat": torch.from_numpy(f["uncond"]).to(dev, torch.bfloat16)})
    model = AttributeDict({"foley_model": gen, "dac_model": fw._KeepLatents(), "device": dev})
    t0 = time.monotonic()
    lat, _ = mu.denoise_process(visual, texts, float(f["audio_len"]), model, cfg, guidance_scale=4.5,
                                num_inference_steps=steps)
    torch.mps.synchronize()
    gen_s = time.monotonic() - t0
    np.save(out, lat.float().cpu().numpy())
    print(json.dumps({"engine": "torch-mps", "load_s": round(load_s, 1), "generate_s": round(gen_s, 1),
                      "per_step_s": round(gen_s / steps, 3), "peak_gb": round(fw.footprint_gb(), 2)}))


def decode(lat, seconds, out):
    import soundfile as sf
    dev = fw._device()
    dac = fw.load_decoder(PATHS, dev)
    with torch.no_grad():
        audio = dac.decode(torch.from_numpy(np.load(lat)).to(dev, torch.float32)).float().cpu().numpy()[0]
    audio = audio[..., : int(round(float(seconds) * fw.SAMPLE_RATE))]
    sf.write(out, np.clip(audio.T, -1, 1), fw.SAMPLE_RATE)
    print("wrote", out)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "encode":
        encode(args[0], args[1], args[2], int(args[4]) if len(args) > 4 else 0)
    elif cmd == "denoise":
        denoise(args[0], args[1], int(args[3]) if len(args) > 3 else 50)
    else:
        decode(*args)
