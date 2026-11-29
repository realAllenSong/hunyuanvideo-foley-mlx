# Verification and benchmark scripts

These scripts produced the numbers in the main README. They need the upstream PyTorch
code and checkpoints, so they are not part of the package or the unit tests. Set the
paths in [`_paths.py`](_paths.py) (environment variables) before running them.

| Script | What it checks |
|---|---|
| `parity.py` | Generator blocks and the full forward pass vs upstream PyTorch, float32 |
| `parity_dac.py` | DAC decoder vs upstream |
| `parity_clap.py`, `parity_siglip.py`, `parity_sync.py` | Each encoder vs transformers / upstream |
| `parity_features.py` | The all-MLX features vs the PyTorch encoders, end to end |
| `e2e_torch.py`, `e2e_mlx.py` | Same features and noise through PyTorch and MLX, compare latents |
| `quant_check.py` | Error of bf16, 8-bit and 4-bit weights against the float32 reference |
| `eval_solvers.py` | Sampler variants (Euler / AB2, steps, guidance span) on 4 clips x 2 seeds |
| `profile_step.py`, `bench_convmlp.py` | Where a denoising step spends its time |
| `encoder_mem.py`, `window_mem.py` | Memory and time of the encoder and generator stages |
| `decode_mlx.py` | Latents to WAV with the MLX decoder |
