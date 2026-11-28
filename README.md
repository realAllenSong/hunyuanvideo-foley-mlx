# HunyuanVideo-Foley on Apple silicon (MLX)

Tencent's [HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) watches a
silent video and generates the sound that goes with it: footsteps when a foot lands, a splash
when someone hits the water. This repository runs its largest model, **XXL**, natively on a Mac
with [MLX](https://github.com/ml-explore/mlx).

| 8 s clip, M3 Max (36 GB) | PyTorch on MPS | **MLX, 8-bit** |
|---|---|---|
| Generation (50 steps) | 116 s | **44.7 s** (2.6× faster) |
| Peak memory, generator | 10.8 GB | **6.7 GB** |
| Model load | 9.7 s | **0.9 s** |
| Same output? | reference | latents within 2 %, same quality scores |

<!-- TODO after the sampler study: faster default (steps/solver) with its measured quality -->

It is the engine behind "sound for a video" in [ThunderTalk](https://github.com/realAllenSong/ThunderTalk),
a free, local voice and audio toolkit for the Mac.

## How faithful is it?

Every layer was checked against the upstream PyTorch code on the real XXL weights:

- **Generator:** one triple-stream block, one single-stream block, and the whole forward pass
  (embedders, sync injection, RoPE, final layer) match to a relative error of 6.5 × 10⁻⁶ in float32.
- **Audio VAE decoder:** 2.1 × 10⁻⁶.
- **End to end:** with the same features and noise, MLX bf16 lands within 1 % of PyTorch,
  8-bit within 2 %. On objective scores (Audiobox Aesthetics PQ, CLAP prompt match) the MLX
  outputs score the same as PyTorch: PQ 6.15–6.17, CLAP 0.46.

We also compared Mac outputs with Tencent's published examples on four clips and four seeds each
(audio-visual sync DeSync, CLAP, PQ): the official examples fall within the spread of seeds.

## Use

```bash
pip install -e .          # mlx, numpy, pyyaml; torch only for converting the checkpoint
python -m foley_mlx.convert /path/to/HunyuanVideo-Foley /path/to/xxl-q8 --bits 8
```

```python
from foley_mlx.sample import load_model, generate
from foley_mlx.dac import load_decoder

model = load_model("xxl-q8")
latents = generate(model, siglip_feat, sync_feat, text_feat, uncond_text_feat, seconds=8.0, seed=0)
audio = load_decoder("xxl-q8")(latents)        # [1, 1, samples] at 48 kHz
```

The visual and text features (SigLIP2, Synchformer, CLAP) come from the upstream encoders;
ThunderTalk runs them on PyTorch in a short-lived process and passes the features over.

## What changed from upstream

- The generator and the VAE decoder are rewritten in MLX; parameter names are unchanged, so
  conversion only reshapes the Conv1d kernels.
- Conv1d layers are stored as Linear over unfolded inputs, so 8- and 4-bit quantization covers
  them too (40 % of the parameters sit in the single-stream conv MLPs).
- The timestep embedder and the final layer stay in full precision: quantizing them changes
  the output far more than everything else together.

## Licence and credit

This is a Model Derivative of Tencent Hunyuan, under the
[Tencent Hunyuan Community License](LICENSE), which **does not apply in the European Union, the
United Kingdom or South Korea**. If you use or redistribute this port, or weights converted with
it, keep the [NOTICE](NOTICE) and credit it as:

> MLX port of HunyuanVideo-Foley by realAllenSong (https://github.com/realAllenSong/hunyuanvideo-foley-mlx)

Questions and commercial enquiries: song@entropinia.com.
