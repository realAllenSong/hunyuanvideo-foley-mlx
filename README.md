<p align="center">
  <img src="assets/logo.svg" width="88" alt="HunyuanVideo-Foley MLX logo" />
</p>

<h1 align="center">HunyuanVideo-Foley MLX</h1>

<p align="center">
  Generate sound effects for a silent video, on your Mac.<br/>
  Tencent's <b>HunyuanVideo-Foley XXL</b> ported to Apple's <a href="https://github.com/ml-explore/mlx">MLX</a>: the whole pipeline, no PyTorch, no GPU server.
</p>

<p align="center">
  <b>2.6× faster than PyTorch on the same Mac, 40 % less memory,</b> every module verified against the original to 10⁻⁶.
</p>

<p align="center">
  <a href="README.zh.md">中文文档</a> · <a href="https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit">Weights (mlx-community)</a> · <a href="#samples">Samples</a> · <a href="https://github.com/realAllenSong/ThunderTalk">Used in ThunderTalk</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Tencent%20Hunyuan%20Community-blue" alt="License: Tencent Hunyuan Community" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20silicon-black" alt="Platform: Apple silicon" />
  <a href="https://github.com/realAllenSong/hunyuanvideo-foley-mlx/actions/workflows/tests.yml"><img src="https://github.com/realAllenSong/hunyuanvideo-foley-mlx/actions/workflows/tests.yml/badge.svg" alt="tests" /></a>
  <img src="https://img.shields.io/badge/MLX-native-orange" alt="MLX native" />
  <a href="https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-mlx--community-yellow" alt="Weights on Hugging Face" /></a>
  <a href="https://github.com/realAllenSong/hunyuanvideo-foley-mlx/stargazers"><img src="https://img.shields.io/github/stars/realAllenSong/hunyuanvideo-foley-mlx?style=social" alt="GitHub stars" /></a>
</p>

---

[HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) watches a video
and generates the sound that goes with it: footsteps when a foot lands, a splash when someone
hits the water, the crackle of a fire. An optional text prompt steers what you hear. This
repository runs its largest model, **XXL**, natively on Apple silicon with MLX, from video
frames to a 48 kHz soundtrack, and can write the video back out with the new audio.

```bash
pip install git+https://github.com/realAllenSong/hunyuanvideo-foley-mlx
foley-mlx clip.mp4 -p "footsteps on gravel"      # → clip.foley.wav and clip.foley.mp4
```

The first run downloads the 6.6 GB model from
[mlx-community](https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit).

## Samples

<table>
  <tr>
    <td align="center" width="50%"><a href="assets/samples/ice.mp4"><img src="assets/samples/ice.jpg" width="100%" alt="A person walks on frozen ice" /></a><br/><sub><b>▶ Ice</b> · <i>"A person walks on frozen ice"</i></sub></td>
    <td align="center" width="50%"><a href="assets/samples/snowboard.mp4"><img src="assets/samples/snowboard.jpg" width="100%" alt="Snowboarding down a snowy slope" /></a><br/><sub><b>▶ Snowboard</b> · <i>"Snowboarding down a snowy slope"</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="assets/samples/fire.mp4"><img src="assets/samples/fire.jpg" width="100%" alt="The crackling of the fire and the occasional pop of burning wood" /></a><br/><sub><b>▶ Fire</b> · <i>"The crackling of the fire and the occasional pop of burning wood"</i></sub></td>
    <td align="center" width="50%"><a href="assets/samples/dive.mp4"><img src="assets/samples/dive.jpg" width="100%" alt="A person dives into a swimming pool" /></a><br/><sub><b>▶ Dive</b> · <i>"A person dives into a swimming pool"</i></sub></td>
  </tr>
</table>

The clips are Tencent's HunyuanVideo-Foley examples with their sound removed; the audio is
this port's output (8-bit XXL, 50 steps, seed 0, one run each, not cherry-picked). Click a
picture to open the video.

## Why this port

| 8 s clip, M3 Max (36 GB) | PyTorch on MPS (upstream) | **MLX, this repo** |
|---|---|---|
| Generator, 50 steps | 116 s | **44.7 s** (2.6× faster) |
| Peak memory, generator | 10.8 GB | **6.7 GB** |
| Whole pipeline, video in to audio out | needs PyTorch + 15 GB of weights | **60 s, 8.6 GB peak, 6.6 GB download** |
| With `--fast` | – | **35 s** |

- **Everything on MLX.** The SigLIP2 and Synchformer video encoders, the CLAP text encoder,
  the XXL flow-matching transformer and the DAC audio decoder are all ported. No PyTorch
  at run time.
- **8-bit without losing quality.** Conv1d layers are stored as Linear over unfolded
  input, so they quantize too (40 % of the parameters sit in them). The timestep
  embedder and final layer stay in bf16: quantizing those two changes the output more
  than everything else together.
- **Any length.** Videos longer than 15 s (the longest training clip) are generated in
  overlapping windows joined with an equal-power crossfade.
- **Flat memory.** Video frames are preprocessed as they are decoded (no raw frames held),
  and the audio decoder runs in 1 s chunks with context: the same audio as one pass, 2.0
  instead of 5.6 GB for a 15 s window.
- **A faster sampler.** `--fast` (second-order AB2, 30 steps, guidance on the first 80 %)
  needs 54 % of the compute and scores the same.

## How faithful is it?

Every module was checked against the upstream PyTorch code on the real XXL weights
(relative error, float32):

| Module | Error vs upstream |
|---|---|
| Generator: triple-stream block, single-stream block, full forward pass | 6.5 × 10⁻⁶ |
| DAC audio decoder | 2.1 × 10⁻⁶ |
| CLAP text encoder | 3 × 10⁻⁶ |
| SigLIP2 vision tower | 2.4 × 10⁻⁶ |
| Synchformer visual encoder | 1.2 × 10⁻⁶ |

Frame sampling and resizing reproduce upstream's torchvision pipeline (features match to
2 × 10⁻⁶). With the same features and noise, bf16 lands within 1 % of the PyTorch latents
and 8-bit within 2 %. On objective scores (audio-visual sync DeSync, CLAP prompt match,
Audiobox Aesthetics PQ) the MLX output scores the same as PyTorch. We also compared Mac
output with Tencent's published GPU examples on four clips and four seeds each: the official
examples fall within the spread of seeds.

### Sampler study

4 clips × 2 seeds, lower DeSync is better sync:

| Sampler | Compute | DeSync ↓ | CLAP ↑ | PQ ↑ |
|---|---|---|---|---|
| Euler, 50 steps (upstream default) | 100 % | 0.59 | 0.38 | 6.11 |
| AB2, 30 steps | 60 % | 0.58 | 0.39 | 5.98 |
| **AB2, 30 steps, guidance on 80 % (`--fast`)** | **54 %** | 0.52 | 0.39 | 5.99 |

The differences are within the spread between seeds, so `--fast` is a free speed-up; the
default stays at upstream's 50 Euler steps.

## Use

### Command line

```bash
foley-mlx video.mp4                                  # sound from the picture alone
foley-mlx video.mp4 -p "rain on a tin roof" --fast   # with a prompt, half the time
foley-mlx video.mp4 --start 30 --duration 12 -o part.wav --no-mux
```

| Option | Default | |
|---|---|---|
| `-p, --prompt` | empty | What the sound should be; often the picture is enough |
| `-o, --output` | `<video>.foley.wav` | 48 kHz mono WAV |
| `--mux` / `--no-mux` | `<video>.foley.mp4` | The video with the new soundtrack (picture copied, not re-encoded) |
| `--start`, `--duration` | whole video | Part of the video to score |
| `--steps`, `--guidance` | 50, 4.5 | Upstream defaults |
| `--fast` | off | AB2, 30 steps, guidance on 80 % |
| `--seed` | 0 | Each window adds its index |
| `--model` | `mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit` | A Hugging Face repo or a local folder |

### Python

```python
from foley_mlx import FoleyPipeline

pipe = FoleyPipeline.from_pretrained()               # downloads the 8-bit model once
audio = pipe("clip.mp4", "footsteps on gravel")      # numpy float32, 48 kHz mono
pipe.save(audio, "clip.wav", video="clip.mp4", mux_to="clip_with_sound.mp4")
```

### mlx-audio

The same model is being added to [mlx-audio](https://github.com/Blaizzy/mlx-audio) as its
first video-to-audio model ([pull request](https://github.com/Blaizzy/mlx-audio/pulls?q=is%3Apr+hunyuanvideo-foley)):

```bash
python -m mlx_audio.v2a.generate --model mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit \
    --video clip.mp4 --output clip.wav --mux clip_with_sound.mp4
```

### In an app

[ThunderTalk](https://github.com/realAllenSong/ThunderTalk), a free local voice and audio
toolkit for the Mac, uses this port for "sound for a video" in its Studio.

## Requirements

- A Mac with Apple silicon (M1 or later) and **16 GB of memory or more**; generation peaks at
  8.6 GB.
- Python 3.10+, about 7 GB of disk for the model.
- Generation time grows with video length: about 7 s of compute per second of video with
  the default sampler on an M3 Max, half that with `--fast`.

## How it works

```mermaid
flowchart LR
    V[Video] -->|8 fps, 512 px| S[SigLIP2<br/>what is on screen]
    V -->|25 fps, 224 px| Y[Synchformer<br/>motion timing]
    P[Prompt] --> C[CLAP<br/>text encoder]
    S --> G[XXL flow-matching transformer<br/>18 + 36 blocks, 8-bit]
    Y --> G
    C --> G
    G -->|latents, 50 Hz| D[DAC decoder] --> A[48 kHz audio]
```

| File | What it is |
|---|---|
| [`foley_mlx/model.py`](foley_mlx/model.py) | The generator (port of `hifi_foley.py`) |
| [`foley_mlx/sample.py`](foley_mlx/sample.py) | Flow-matching sampler: Euler (upstream) and AB2, guidance span |
| [`foley_mlx/dac.py`](foley_mlx/dac.py) | DAC VAE decoder with chunked decoding |
| [`foley_mlx/siglip.py`](foley_mlx/siglip.py), [`synchformer.py`](foley_mlx/synchformer.py), [`clap_text.py`](foley_mlx/clap_text.py) | The three encoders |
| [`foley_mlx/features.py`](foley_mlx/features.py) | Frame sampling and preprocessing, as upstream |
| [`foley_mlx/pipeline.py`](foley_mlx/pipeline.py), [`cli.py`](foley_mlx/cli.py) | End-to-end pipeline, windows, WAV and video output |
| [`foley_mlx/convert.py`](foley_mlx/convert.py) | PyTorch checkpoints to MLX |
| [`scripts/`](scripts/) | The parity checks and benchmarks behind the numbers above |

## Convert the weights yourself

Ready-made 8-bit weights are on
[mlx-community](https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit). To
convert from Tencent's checkpoints (bf16, 8- or 4-bit):

```bash
pip install "hunyuanvideo-foley-mlx[convert] @ git+https://github.com/realAllenSong/hunyuanvideo-foley-mlx"
huggingface-cli download tencent/HunyuanVideo-Foley --local-dir HunyuanVideo-Foley
mv HunyuanVideo-Foley/hunyuanvideo_foley_xxl.pth HunyuanVideo-Foley/hunyuanvideo_foley.pth
python -m foley_mlx.convert HunyuanVideo-Foley xxl-mlx-8bit --bits 8
```

SigLIP2 and CLAP are downloaded from Hugging Face during conversion. The output folder also
loads with `mlx_audio.v2a.load`.

## FAQ

**Can I run HunyuanVideo-Foley on a Mac?** Yes, this is what the repository is for. It runs
the XXL model on any Apple silicon Mac with 16 GB of memory or more, without PyTorch or CUDA.

**How long does it take?** On an M3 Max, about 60 s for an 8 s clip with the default 50
steps and 35 s with `--fast`, after a one-time model load.

**Does it sound as good as Tencent's GPU version?** On objective scores it matches the PyTorch
model, and Tencent's published GPU examples fall within the spread of our seeds. Listen to the
[samples](#samples).

**Do I need a prompt?** No. The picture alone usually works; a prompt helps when the sound
is ambiguous or off screen.

**What video formats work?** Anything PyAV/FFmpeg can decode (MP4, MOV, MKV, WebM, …), any
resolution and frame rate.

**Is there a 4-bit version?** `--bits 4` converts one, but only the 8-bit model has been
through the quality evaluation above, so it is the one we publish and recommend.

**Can I use it commercially?** The model is under the Tencent Hunyuan Community License,
which allows commercial use within its terms (including a separate licence above 100 million
monthly active users) and does not apply in the EU, the UK or South Korea. Read
[LICENSE](LICENSE).

## Citation

If you use this port, please cite HunyuanVideo-Foley and credit the port
([CITATION.cff](CITATION.cff)):

```bibtex
@misc{shan2025hunyuanvideofoley,
  title  = {HunyuanVideo-Foley: Multimodal Diffusion with Representation Alignment for High-Fidelity Foley Audio Generation},
  author = {Sizhe Shan and Qiulin Li and Yutao Cui and Miles Yang and Yuehai Wang and Qun Yang and Jin Zhou and Zhao Zhong},
  year   = {2025},
  eprint = {2508.16930},
  archivePrefix = {arXiv}
}
```

## License and credit

This is a Model Derivative of Tencent Hunyuan under the
[Tencent Hunyuan Community License](LICENSE), which **does not apply in the European Union,
the United Kingdom or South Korea**. If you use or redistribute this port, or weights
converted with it, keep the [NOTICE](NOTICE) and credit it as:

> MLX port of HunyuanVideo-Foley by realAllenSong (https://github.com/realAllenSong/hunyuanvideo-foley-mlx)

Questions and commercial enquiries: song@entropinia.com.

If this saved you a GPU, a ⭐ helps others find it.

## Acknowledgments

- [Tencent Hunyuan](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) for HunyuanVideo-Foley
- [Apple MLX](https://github.com/ml-explore/mlx) for the framework
- [Google SigLIP2](https://huggingface.co/google/siglip2-base-patch16-512), [LAION CLAP](https://huggingface.co/laion/larger_clap_general) and [Synchformer](https://github.com/v-iashin/Synchformer) for the encoders
- [mlx-audio](https://github.com/Blaizzy/mlx-audio) and [mlx-community](https://huggingface.co/mlx-community)
