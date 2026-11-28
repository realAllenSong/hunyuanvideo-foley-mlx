import time, sys
import mlx.core as mx, mlx.nn as nn
T, C, H = 1064, 1536, 4096   # batch 2 x 532 tokens flattened in time is not the same, keep B=2
x = mx.random.normal((2, 532, C)).astype(mx.bfloat16)
W1 = (mx.random.normal((H, 3, C)) * 0.02).astype(mx.bfloat16); W3 = (mx.random.normal((H, 3, C)) * 0.02).astype(mx.bfloat16)
W2 = (mx.random.normal((C, 3, H)) * 0.02).astype(mx.bfloat16)
def timeit(fn, n=20):
    mx.eval(fn()); t0 = time.monotonic()
    for _ in range(n): mx.eval(fn())
    return (time.monotonic() - t0) / n * 1000
def unfold(z):
    zp = mx.pad(z, [(0, 0), (1, 1), (0, 0)]); n = zp.shape[1] - 2
    return mx.concatenate([zp[:, j:j + n] for j in range(3)], -1)
flat = lambda W: W.reshape(W.shape[0], -1)
F1, F3, F2 = flat(W1), flat(W3), flat(W2)
def v_unfold(z):
    u = unfold(z); return unfold(nn.silu(u @ F1.T) * (u @ F3.T)) @ F2.T
def v_conv(z):
    a = mx.conv1d(z, W1, padding=1); b = mx.conv1d(z, W3, padding=1); return mx.conv1d(nn.silu(a) * b, W2, padding=1)
def shifted(z, W):
    zp = mx.pad(z, [(0, 0), (1, 1), (0, 0)]); n = z.shape[1]
    return zp[:, 0:n] @ W[:, 0].T + zp[:, 1:n + 1] @ W[:, 1].T + zp[:, 2:n + 2] @ W[:, 2].T
def v_shift(z):
    return shifted(nn.silu(shifted(z, W1)) * shifted(z, W3), W2)
W13 = mx.concatenate([F1, F3], 0)
def v_fused(z):
    u = unfold(z); h = u @ W13.T; a, b = mx.split(h, 2, -1); return unfold(nn.silu(a) * b) @ F2.T
q = lambda F: mx.quantize(F, 64, 8)
Q1, Q3, Q2, Q13 = q(F1), q(F3), q(F2), q(W13)
qmm = lambda u, Q: mx.quantized_matmul(u, *Q, transpose=True, group_size=64, bits=8)
def v_q8(z):
    u = unfold(z); return qmm(unfold(nn.silu(qmm(u, Q1)) * qmm(u, Q3)), Q2)
def v_q8_fused(z):
    u = unfold(z); a, b = mx.split(qmm(u, Q13), 2, -1); return qmm(unfold(nn.silu(a) * b), Q2)
ref = v_unfold(x)
for name, fn in [("unfold bf16", v_unfold), ("native conv1d bf16", v_conv), ("3 shifted matmuls bf16", v_shift),
                 ("unfold + fused w1|w3 bf16", v_fused), ("unfold q8 (current)", v_q8), ("unfold q8 fused w1|w3", v_q8_fused)]:
    out = fn(x); err = float(mx.linalg.norm((out - ref).astype(mx.float32)) / mx.linalg.norm(ref.astype(mx.float32)))
    print(f"{name:28s} {timeit(lambda: fn(x)):7.2f} ms   rel vs unfold-bf16 {err:.1e}")
