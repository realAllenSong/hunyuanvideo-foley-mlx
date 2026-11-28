"""Where the test scripts find things. Set these for your machine:

  THUNDERTALK_SRC   a ThunderTalk checkout (its foley worker loads the upstream encoders)
  FOLEY_MODELS      folder holding hunyuanvideo-foley/, siglip2-base-patch16-512/, larger-clap-general/
  FOLEY_MLX         folder of converted weights (xxl-bf16/, xxl-q8/, ...)
  FOLEY_TEST_OUT    where evaluation outputs go
"""
import os
from pathlib import Path

THUNDERTALK_SRC = os.environ.get("THUNDERTALK_SRC", str(Path.home() / "ThunderTalk"))
MODELS = os.environ.get("FOLEY_MODELS", str(Path.home() / ".thundertalk/models"))
MLX_WEIGHTS = Path(os.environ.get("FOLEY_MLX", str(Path.home() / ".cache/foley-mlx")))
TEST_OUT = Path(os.environ.get("FOLEY_TEST_OUT", str(Path.home() / "foley-mlx-tests")))
