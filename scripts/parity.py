"""Parity of the MLX port against the upstream PyTorch code, in float32, on real weights.

1. one TwoStreamCABlock and one SingleStreamBlock (block 0 of each)
2. a whole model cut to 1 triple + 1 single block (embedders, sync injection, RoPE, final layer)

usage: python scripts/parity.py <weights dir> [--upstream-setup /path/to/tt-foley]
Needs the upstream package importable (ThunderTalk's foley runtime provides it).
"""
import argparse
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foley_mlx import model as M  # noqa: E402
from foley_mlx.convert import torch_to_mlx  # noqa: E402


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def sub(sd, prefix):
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def to_mlx_f32(sd):
    return [(k, torch_to_mlx(k, v).astype(mx.float32)) for k, v in sd.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--upstream-setup", default=__import__("_paths").THUNDERTALK_SRC)
    a = ap.parse_args()
    sys.path.insert(0, a.upstream_setup)
    from thundertalk.core.foley_worker import _prepare_imports
    _prepare_imports()
    import torch
    import yaml
    from hunyuanvideo_foley.models import hifi_foley as H
    from hunyuanvideo_foley.models.nn.posemb_layers import get_nd_rotary_pos_embed
    from hunyuanvideo_foley.utils.config_utils import AttributeDict

    torch.manual_seed(0)
    W = Path(a.weights)
    sd = torch.load(W / "hunyuanvideo_foley.pth", map_location="cpu", weights_only=True, mmap=True)
    cfg_dict = yaml.safe_load((W / "config.yaml").read_text())
    kw = cfg_dict["model_config"]["model_kwargs"]
    h, heads = kw["hidden_size"], kw["num_heads"]
    B, NA, NV, NT = 2, 533, 85, 77

    # --- 1a. triple block 0
    tb = H.TwoStreamCABlock(h, heads, kw["mlp_ratio"], qk_norm=True, qk_norm_type="rms", qkv_bias=True,
                            interleaved_audio_visual_rope=True).float().eval()
    tb.load_state_dict({k: v.float() for k, v in sub(sd, "triple_blocks.0.").items()})
    mb = M.TwoStreamCABlock(h, heads, kw["mlp_ratio"])
    mb.load_weights(to_mlx_f32(sub(sd, "triple_blocks.0.")), strict=True)
    audio, cond, vcond = torch.randn(B, NA, h), torch.randn(B, NT, h), torch.randn(B, NV, h)
    vec = torch.randn(B, h)
    cos, sin = get_nd_rotary_pos_embed([h // heads], [NA * 2], theta=10000, use_real=True)
    with torch.no_grad():
        ta, _, tv = tb(audio, cond, vcond, None, vec, (cos, sin), None, None)
    cache = {}
    rope_fn = lambda n: cache.setdefault(n, M.rope_tables(n, h // heads, 10000.0))
    ma, mv = mb(mx.array(audio.numpy()), mx.array(cond.numpy()), mx.array(vcond.numpy()), mx.array(vec.numpy()),
                rope_fn(NA * 2), rope_fn)
    print(f"triple block 0: audio rel {rel(ma, ta.numpy()):.2e}  visual rel {rel(mv, tv.numpy()):.2e}")

    # --- 1b. single block 0
    sb = H.SingleStreamBlock(h, heads, kw["mlp_ratio"]).float().eval()
    sb.load_state_dict({k: v.float() for k, v in sub(sd, "single_blocks.0.").items()})
    ms = M.SingleStreamBlock(h, heads, kw["mlp_ratio"])
    ms.load_weights(to_mlx_f32(sub(sd, "single_blocks.0.")), strict=True)
    x, c = torch.randn(B, NA, h), torch.randn(B, NA, h)
    cos, sin = get_nd_rotary_pos_embed([h // heads], [NA], theta=10000, use_real=True)
    with torch.no_grad():
        ts = sb(x, c, (cos, sin))
    out = ms(mx.array(x.numpy()), mx.array(c.numpy()), rope_fn(NA))
    print(f"single block 0: rel {rel(out, ts.numpy()):.2e}")

    # --- 2. whole model cut to 1+1 blocks
    small = dict(cfg_dict)
    small["model_config"] = dict(cfg_dict["model_config"])
    small["model_config"]["model_kwargs"] = dict(kw, depth_triple_blocks=1, depth_single_blocks=1)
    from hunyuanvideo_foley.utils.config_utils import load_yaml
    tcfg = load_yaml(str(W / "config.yaml"))
    tcfg.model_config.model_kwargs["depth_triple_blocks"] = 1
    tcfg.model_config.model_kwargs["depth_single_blocks"] = 1
    tm = H.HunyuanVideoFoley(tcfg, dtype=torch.float32).float().eval()
    keep = {k: v.float() for k, v in sd.items()
            if not (k.startswith("triple_blocks.") or k.startswith("single_blocks."))
            or k.startswith("triple_blocks.0.") or k.startswith("single_blocks.0.")}
    missing, unexpected = tm.load_state_dict(keep, strict=False)
    assert not unexpected, unexpected
    mcfg = M.FoleyConfig.from_yaml_dict(small)
    mm = M.HunyuanVideoFoley(mcfg)
    mm.compute_dtype = mx.float32
    mm.load_weights(to_mlx_f32({k: sd[k] for k in keep}), strict=True)
    T = NA
    xlat = torch.randn(B, kw["audio_vae_latent_dim"], T)
    t = torch.tensor([980.0, 980.0])
    clip = torch.randn(B, NV, kw["clip_dim"])
    text = torch.randn(B, NT, kw["condition_dim"])
    sync = torch.randn(B, 256, kw["sync_feat_dim"])
    with torch.no_grad():
        ref = tm(x=xlat, t=t, cond=text, clip_feat=clip, sync_feat=sync)["x"]
    got = mm(mx.array(xlat.numpy()), mx.array(t.numpy()), mx.array(clip.numpy()), mx.array(text.numpy()),
             mx.array(sync.numpy()))
    print(f"model (1+1 blocks): rel {rel(got, ref.numpy()):.2e}   missing={len(missing)}")


def _attr(d):
    from hunyuanvideo_foley.utils.config_utils import AttributeDict
    if isinstance(d, dict):
        return AttributeDict({k: _attr(v) for k, v in d.items()})
    return d


if __name__ == "__main__":
    main()
