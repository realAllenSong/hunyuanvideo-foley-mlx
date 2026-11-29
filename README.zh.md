<p align="center">
  <img src="assets/logo.svg" width="88" alt="HunyuanVideo-Foley MLX 图标" />
</p>

<h1 align="center">HunyuanVideo-Foley MLX</h1>

<p align="center">
  在 Mac 上给无声视频配音效。<br/>
  把腾讯混元的 <b>HunyuanVideo-Foley XXL</b> 完整移植到苹果的 <a href="https://github.com/ml-explore/mlx">MLX</a>：整条流程都在本机运行，不需要 PyTorch，也不需要 GPU 服务器。
</p>

<p align="center">
  <b>同一台 Mac 上比 PyTorch 快 2.6 倍，内存少 40%</b>，每个模块都和原版逐层对照，误差在 10⁻⁶ 量级。
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit">模型权重（mlx-community）</a> · <a href="#效果示例">效果示例</a> · <a href="https://github.com/realAllenSong/ThunderTalk">ThunderTalk 中的应用</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Tencent%20Hunyuan%20Community-blue" alt="许可证：Tencent Hunyuan Community" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20silicon-black" alt="平台：Apple silicon" />
  <a href="https://github.com/realAllenSong/hunyuanvideo-foley-mlx/actions/workflows/tests.yml"><img src="https://github.com/realAllenSong/hunyuanvideo-foley-mlx/actions/workflows/tests.yml/badge.svg" alt="tests" /></a>
  <img src="https://img.shields.io/badge/MLX-native-orange" alt="MLX 原生" />
  <a href="https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-mlx--community-yellow" alt="Hugging Face 权重" /></a>
  <a href="https://github.com/realAllenSong/hunyuanvideo-foley-mlx/stargazers"><img src="https://img.shields.io/github/stars/realAllenSong/hunyuanvideo-foley-mlx?style=social" alt="GitHub stars" /></a>
</p>

---

[HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) 看一段视频，就能生成和画面同步的声音：脚落地有脚步声，人入水有水花声，篝火有噼啪声。你也可以加一句文字提示，告诉它想要什么声音。本仓库在 Apple 芯片上用 MLX 原生运行它最大的 **XXL** 模型，从视频画面一路生成 48 kHz 的音轨，还能直接导出带新音轨的视频。

```bash
pip install git+https://github.com/realAllenSong/hunyuanvideo-foley-mlx
foley-mlx clip.mp4 -p "footsteps on gravel"      # 生成 clip.foley.wav 和 clip.foley.mp4
```

第一次运行会从 [mlx-community](https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit) 下载 6.6 GB 的模型。

## 效果示例

<table>
  <tr>
    <td align="center" width="50%"><a href="assets/samples/ice.mp4"><img src="assets/samples/ice.jpg" width="100%" alt="A person walks on frozen ice" /></a><br/><sub><b>▶ 冰面行走</b> · <i>"A person walks on frozen ice"</i></sub></td>
    <td align="center" width="50%"><a href="assets/samples/snowboard.mp4"><img src="assets/samples/snowboard.jpg" width="100%" alt="Snowboarding down a snowy slope" /></a><br/><sub><b>▶ 单板滑雪</b> · <i>"Snowboarding down a snowy slope"</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="assets/samples/fire.mp4"><img src="assets/samples/fire.jpg" width="100%" alt="The crackling of the fire and the occasional pop of burning wood" /></a><br/><sub><b>▶ 篝火</b> · <i>"The crackling of the fire and the occasional pop of burning wood"</i></sub></td>
    <td align="center" width="50%"><a href="assets/samples/dive.mp4"><img src="assets/samples/dive.jpg" width="100%" alt="A person dives into a swimming pool" /></a><br/><sub><b>▶ 跳水</b> · <i>"A person dives into a swimming pool"</i></sub></td>
  </tr>
</table>

视频来自腾讯 HunyuanVideo-Foley 的官方示例，我们去掉了原声，音频全部由本移植版生成（8 位 XXL，50 步，种子 0，每段只跑一次，没有挑选）。点击图片即可打开视频。

## 为什么用这个移植版

| 8 秒视频，M3 Max（36 GB） | PyTorch + MPS（原版） | **MLX，本仓库** |
|---|---|---|
| 生成模型，50 步 | 116 秒 | **44.7 秒**（快 2.6 倍） |
| 生成模型内存峰值 | 10.8 GB | **6.7 GB** |
| 整条流程（视频进、音频出） | 需要 PyTorch 和 15 GB 权重 | **60 秒，峰值 8.6 GB，下载 6.6 GB** |
| 加 `--fast` | – | **35 秒** |

- **全部跑在 MLX 上。** SigLIP2、Synchformer 两个视频编码器，CLAP 文本编码器，XXL 流匹配生成模型，以及 DAC 音频解码器，全部移植完成，运行时不需要 PyTorch。
- **8 位量化，质量不变。** 卷积层改写成对展开输入的线性层，因此也能一起量化（40% 的参数都在这些层里）。时间步嵌入和最后一层保留 bf16：只量化这两层带来的偏差，比其余所有层加起来还大。
- **任意长度。** 超过 15 秒（训练时最长的片段）的视频会分成相互重叠的窗口生成，再用等功率交叉淡化拼接。
- **内存平稳。** 视频帧边解码边预处理，不保留原始帧；音频解码按 1 秒分段、前后带上下文，结果与整段解码逐位相同，15 秒窗口的解码内存从 5.6 GB 降到 2.0 GB。
- **更快的采样。** `--fast`（二阶 AB2，30 步，前 80% 的步数用引导）只需 54% 的计算量，评分持平。

## 和原版有多一致？

每个模块都在真实 XXL 权重上和腾讯的 PyTorch 代码逐一对照（float32，相对误差）：

| 模块 | 与原版的误差 |
|---|---|
| 生成模型：三流块、单流块、完整前向 | 6.5 × 10⁻⁶ |
| DAC 音频解码器 | 2.1 × 10⁻⁶ |
| CLAP 文本编码器 | 3 × 10⁻⁶ |
| SigLIP2 视觉编码器 | 2.4 × 10⁻⁶ |
| Synchformer 视觉编码器 | 1.2 × 10⁻⁶ |

抽帧和缩放完全复现了原版的 torchvision 流程（特征误差 2 × 10⁻⁶）。在相同特征、相同噪声下，bf16 与 PyTorch 的结果相差不到 1%，8 位不到 2%。客观指标（音画同步 DeSync、CLAP 文本匹配、Audiobox Aesthetics PQ）上，MLX 输出与 PyTorch 持平。我们还在 4 段视频、每段 4 个种子上，把 Mac 的输出和腾讯官方用 GPU 生成的示例做了对比：官方示例落在不同种子之间的正常波动范围内。

### 采样器评测

4 段视频 × 2 个种子，DeSync 越低代表音画越同步：

| 采样器 | 计算量 | DeSync ↓ | CLAP ↑ | PQ ↑ |
|---|---|---|---|---|
| Euler，50 步（原版默认） | 100% | 0.59 | 0.38 | 6.11 |
| AB2，30 步 | 60% | 0.58 | 0.39 | 5.98 |
| **AB2，30 步，前 80% 用引导（`--fast`）** | **54%** | 0.52 | 0.39 | 5.99 |

这些差异都在不同种子之间的波动范围内，所以 `--fast` 几乎是白捡的提速；默认仍保持原版的 50 步 Euler。

## 使用方法

### 命令行

```bash
foley-mlx video.mp4                                  # 只看画面生成声音
foley-mlx video.mp4 -p "rain on a tin roof" --fast   # 加提示词，用一半时间
foley-mlx video.mp4 --start 30 --duration 12 -o part.wav --no-mux
```

| 选项 | 默认值 | 说明 |
|---|---|---|
| `-p, --prompt` | 空 | 想要的声音；很多时候只靠画面就够了 |
| `-o, --output` | `<视频名>.foley.wav` | 48 kHz 单声道 WAV |
| `--mux` / `--no-mux` | `<视频名>.foley.mp4` | 带新音轨的视频（画面直接复制，不重新编码） |
| `--start`、`--duration` | 整段视频 | 只处理其中一段 |
| `--steps`、`--guidance` | 50、4.5 | 原版默认值 |
| `--fast` | 关 | AB2，30 步，前 80% 用引导 |
| `--seed` | 0 | 每个窗口在此基础上加上窗口序号 |
| `--model` | `mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit` | Hugging Face 仓库或本地文件夹 |

### Python

```python
from foley_mlx import FoleyPipeline

pipe = FoleyPipeline.from_pretrained()               # 第一次会下载 8 位模型
audio = pipe("clip.mp4", "footsteps on gravel")      # numpy float32，48 kHz 单声道
pipe.save(audio, "clip.wav", video="clip.mp4", mux_to="clip_with_sound.mp4")
```

### mlx-audio

这个模型正在作为第一个「视频到音频」模型加入 [mlx-audio](https://github.com/Blaizzy/mlx-audio)（[PR](https://github.com/Blaizzy/mlx-audio/pulls?q=is%3Apr+hunyuanvideo-foley)）：

```bash
python -m mlx_audio.v2a.generate --model mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit \
    --video clip.mp4 --output clip.wav --mux clip_with_sound.mp4
```

### 在应用里使用

免费的本地语音与音频工具箱 [ThunderTalk](https://github.com/realAllenSong/ThunderTalk) 在 Studio 的「给视频配音效」中使用了这个移植版。

## 运行要求

- Apple 芯片的 Mac（M1 及以上），**内存 16 GB 以上**；生成时峰值约 8.6 GB。
- Python 3.10+，模型约占 7 GB 磁盘。
- 生成时间随视频长度增加：在 M3 Max 上，默认采样每秒视频约需 7 秒计算，`--fast` 约为一半。

## 工作原理

```mermaid
flowchart LR
    V[视频] -->|8 fps, 512 px| S[SigLIP2<br/>画面内容]
    V -->|25 fps, 224 px| Y[Synchformer<br/>动作时机]
    P[提示词] --> C[CLAP<br/>文本编码器]
    S --> G[XXL 流匹配生成模型<br/>18 + 36 层, 8 位]
    Y --> G
    C --> G
    G -->|50 Hz 潜变量| D[DAC 解码器] --> A[48 kHz 音频]
```

| 文件 | 内容 |
|---|---|
| [`foley_mlx/model.py`](foley_mlx/model.py) | 生成模型（`hifi_foley.py` 的移植） |
| [`foley_mlx/sample.py`](foley_mlx/sample.py) | 流匹配采样器：Euler（原版）与 AB2，引导步数比例 |
| [`foley_mlx/dac.py`](foley_mlx/dac.py) | DAC 音频解码器，支持分段解码 |
| [`foley_mlx/siglip.py`](foley_mlx/siglip.py)、[`synchformer.py`](foley_mlx/synchformer.py)、[`clap_text.py`](foley_mlx/clap_text.py) | 三个编码器 |
| [`foley_mlx/features.py`](foley_mlx/features.py) | 与原版一致的抽帧和预处理 |
| [`foley_mlx/pipeline.py`](foley_mlx/pipeline.py)、[`cli.py`](foley_mlx/cli.py) | 端到端流程、分窗口、WAV 与视频输出 |
| [`foley_mlx/convert.py`](foley_mlx/convert.py) | PyTorch 权重转 MLX |
| [`scripts/`](scripts/) | 上面所有数字背后的对照测试和性能测试 |

## 自己转换权重

现成的 8 位权重在 [mlx-community](https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit)。如果想从腾讯的原始权重自己转换（bf16、8 位或 4 位）：

```bash
pip install "hunyuanvideo-foley-mlx[convert] @ git+https://github.com/realAllenSong/hunyuanvideo-foley-mlx"
huggingface-cli download tencent/HunyuanVideo-Foley --local-dir HunyuanVideo-Foley
mv HunyuanVideo-Foley/hunyuanvideo_foley_xxl.pth HunyuanVideo-Foley/hunyuanvideo_foley.pth
python -m foley_mlx.convert HunyuanVideo-Foley xxl-mlx-8bit --bits 8
```

转换时会自动从 Hugging Face 下载 SigLIP2 和 CLAP。转换结果也可以直接用 `mlx_audio.v2a.load` 加载。

## 常见问题

**能在 Mac 上跑 HunyuanVideo-Foley 吗？** 能，这正是本仓库的用途。任何内存 16 GB 以上的 Apple 芯片 Mac 都能运行 XXL 模型，不需要 PyTorch 或 CUDA。

**要多久？** 在 M3 Max 上，模型加载好之后，8 秒视频默认 50 步约 60 秒，`--fast` 约 35 秒。

**效果和腾讯的 GPU 版一样吗？** 客观指标与 PyTorch 版持平，腾讯官方的 GPU 示例也落在我们不同种子的波动范围内。可以直接听听[效果示例](#效果示例)。

**一定要写提示词吗？** 不用。大多数时候只靠画面就可以；声音来源不明显或者在画面外时，加一句提示词会更好。

**支持哪些视频格式？** PyAV/FFmpeg 能解码的都可以（MP4、MOV、MKV、WebM 等），分辨率和帧率不限。

**有 4 位版本吗？** `--bits 4` 可以转换出来，但只有 8 位版本经过了上面的质量评测，所以我们发布和推荐的是 8 位。

**可以商用吗？** 模型使用腾讯混元社区许可证，在其条款范围内允许商用（月活超过 1 亿的产品需要另向腾讯申请），并且不适用于欧盟、英国和韩国。请阅读 [LICENSE](LICENSE)。

## 引用

如果你使用了这个移植版，请引用 HunyuanVideo-Foley 并注明移植来源（[CITATION.cff](CITATION.cff)）：

```bibtex
@misc{shan2025hunyuanvideofoley,
  title  = {HunyuanVideo-Foley: Multimodal Diffusion with Representation Alignment for High-Fidelity Foley Audio Generation},
  author = {Sizhe Shan and Qiulin Li and Yutao Cui and Miles Yang and Yuehai Wang and Qun Yang and Jin Zhou and Zhao Zhong},
  year   = {2025},
  eprint = {2508.16930},
  archivePrefix = {arXiv}
}
```

## 许可证与署名

本仓库是腾讯混元的模型衍生作品，使用[腾讯混元社区许可证](LICENSE)，**该许可证不适用于欧盟、英国和韩国**。如果你使用或再分发本移植版，或用它转换出的权重，请保留 [NOTICE](NOTICE)，并注明：

> MLX port of HunyuanVideo-Foley by realAllenSong (https://github.com/realAllenSong/hunyuanvideo-foley-mlx)

问题与商务合作：song@entropinia.com。

如果它帮你省下了一块 GPU，点个 ⭐ 能让更多人找到它。

## 致谢

- [腾讯混元](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) 的 HunyuanVideo-Foley
- [Apple MLX](https://github.com/ml-explore/mlx) 框架
- 编码器来自 [Google SigLIP2](https://huggingface.co/google/siglip2-base-patch16-512)、[LAION CLAP](https://huggingface.co/laion/larger_clap_general) 和 [Synchformer](https://github.com/v-iashin/Synchformer)
- [mlx-audio](https://github.com/Blaizzy/mlx-audio) 与 [mlx-community](https://huggingface.co/mlx-community)
