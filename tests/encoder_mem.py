"""Encoder stage memory/time vs batch sizes. usage: encoder_mem.py <video> <siglip_batch> <sync_batch>"""
import sys, time, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from _paths import MODELS, THUNDERTALK_SRC  # noqa: E402
sys.path.insert(0, THUNDERTALK_SRC)
from thundertalk.core import foley_worker as fw
fw._prepare_imports()
import torch
W = MODELS
P = {"weights": f"{W}/hunyuanvideo-foley", "siglip2": f"{W}/siglip2-base-patch16-512", "clap": f"{W}/larger-clap-general"}
video, sb, yb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fw.SIGLIP_BATCH, fw.SYNC_BATCH = sb, yb
fw._sync_features.__defaults__ = (yb,)
m = fw._Meter(); m.enter("load")
dev = fw._device(); t = time.monotonic()
enc, cfg = fw.load_feature_models(P, dev); load_s = time.monotonic() - t
m.enter("encode"); t = time.monotonic()
v, tx, al = fw.encode_window(video, 0.0, fw.video_seconds(video), "x", enc, cfg); torch.mps.synchronize()
enc_s = time.monotonic() - t
print(json.dumps({"siglip_batch": sb, "sync_batch": yb, "load_s": round(load_s, 1), "encode_s": round(enc_s, 1),
                  "peaks_gb": m.close(), "mps_driver_gb": round(torch.mps.driver_allocated_memory() / 1e9, 2)}))
