"""Unit tests that need no weights: python -m pytest tests"""
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from foley_mlx import pipeline
from foley_mlx.dac import DACDecoder
from foley_mlx.model import Conv1d, FoleyConfig, HunyuanVideoFoley
from foley_mlx.sample import sigmas


def test_sigmas():
    s = sigmas(50)
    assert len(s) == 51 and s[0] == 1.0 and abs(s[-1]) < 1e-12
    assert all(a > b for a, b in zip(s, s[1:]))


@pytest.mark.parametrize("seconds", [3.0, 15.0, 15.5, 29.33, 61.0])
def test_windows_cover_the_video(seconds):
    spans = pipeline.windows(seconds)
    assert spans[0][0] == 0.0
    assert abs(spans[-1][0] + spans[-1][1] - seconds) < 0.01
    for (s0, l0), (s1, _) in zip(spans, spans[1:]):
        assert l0 <= pipeline.WINDOW_SECONDS
        assert abs(s0 + l0 - s1 - pipeline.OVERLAP_SECONDS) < 0.01


def test_join_crossfades_only_the_overlap():
    spans = pipeline.windows(29.0)
    pieces = [np.ones(int(round(l * 100)), dtype=np.float32) for _, l in spans]
    out = pipeline.join(pieces, [s for s, _ in spans], 29.0, sr=100)
    assert out.shape == (2900,)
    assert np.allclose(out[:900], 1.0) and np.allclose(out[-900:], 1.0)


def test_tiny_generator_forward():
    cfg = FoleyConfig(depth_triple_blocks=1, depth_single_blocks=1, hidden_size=64, num_heads=2,
                      audio_vae_latent_dim=8, condition_dim=16, clip_dim=16, sync_feat_dim=16)
    g = HunyuanVideoFoley(cfg)
    v = g(mx.random.normal((2, 8, 25)), mx.array([1000.0, 500.0]), mx.zeros((2, 8, 16)),
          mx.zeros((2, 7, 16)), mx.zeros((2, 24, 16)))
    assert v.shape == (2, 8, 25) and v.dtype == mx.float32


def test_conv1d_is_a_convolution():
    conv = Conv1d(4, 6, 3, padding=1)
    x = mx.random.normal((1, 9, 4))
    ref = mx.conv1d(x, conv.weight.reshape(6, 3, 4), padding=1) + conv.bias
    assert mx.allclose(conv(x), ref, atol=1e-5).item()


def test_chunked_decode_matches_one_pass():
    dec = DACDecoder(latent_dim=8, decoder_dim=32, decoder_rates=(2, 3))
    z = mx.random.normal((1, 8, 47), key=mx.random.key(2))
    assert mx.allclose(dec.decode(z, chunk=10, context=8), dec(z), atol=1e-5).item()


def test_write_wav_and_mux():
    av = pytest.importorskip("av")
    with tempfile.TemporaryDirectory() as d:
        src, out, wav = Path(d) / "in.mp4", Path(d) / "out.mp4", Path(d) / "a.wav"
        with av.open(str(src), "w") as c:
            s = c.add_stream("mpeg4", rate=25)
            s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
            for i in range(50):
                frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 5, np.uint8), format="rgb24")
                for p in s.encode(frame):
                    c.mux(p)
            for p in s.encode(None):
                c.mux(p)
        assert abs(pipeline.video_seconds(str(src)) - 2.0) < 0.1
        tone = (0.1 * np.sin(np.arange(96000) / 48000 * 2 * np.pi * 440)).astype(np.float32)
        pipeline.write_wav(wav, tone)
        pipeline.mux(src, tone, out)
        with av.open(str(out)) as c:
            assert len(c.streams.video) == 1 and c.streams.audio[0].sample_rate == 48000
        assert wav.stat().st_size == 44 + 2 * 96000


def test_cli_parser():
    from foley_mlx.cli import parser
    a = parser().parse_args(["clip.mp4", "-p", "rain", "--fast"])
    assert a.fast and a.prompt == "rain" and a.model == pipeline.DEFAULT_REPO
