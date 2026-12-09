# EarthCast Task 08 — Tensor Engine & Reverse-Mode Autodiff Verification

## Provenance & Protocol
- Mode: `full` | Data source: `real_antalya_guarded` | Seed: `42`
- Git commit: `310363893c3fae32113aa5aecc433898a04992d4` | Tracked tree clean: `True`
- Holdout 2025 accessed: `False`
- Python `3.10.12` | NumPy `2.2.6` | PyTorch `2.14.1+cpu`

## Verification Highlights
- Finite-difference gradcheck (`eps=1e-6`): **34/34** cases passed.
- PyTorch `float64` autograd parity: **12/12** cases passed (atol=`1e-10`, rtol=`1e-8`).
- 140-feature analytical vs autodiff gradient max |diff|: `6.217e-15`.
- Linear regression training parity (epochs=15): final param max |diff|=`0.000e+00`, dev_2023 RMSE manual=`10.296232` vs autodiff=`10.296232`.
- Classification training parity: unweighted param diff=`0.000e+00`, balanced param diff=`1.332e-15`.
- Numerical stability: extreme BCE `[-1000..1000]` all finite=`True`, depth-250 iterative traversal passed=`True`.

## Runtime Benchmark (Median ms, Warm-Up Excluded)

| Shape | Implementation | Median (ms) | IQR (ms) | Forward (ms) | Backward (ms) |
|---|---|---:|---:|---:|---:|
| 128x32 | Autodiff Total (float64) | 0.317 | 0.020 | 0.159 | 0.156 |
| 128x32 | Analytical NumPy (float64) | 0.014 | 0.000 | 0.014 | 0.000 |
| 128x32 | PyTorch Total (float64) | 0.140 | 0.014 | 0.049 | 0.091 |
| 512x140 | Autodiff Total (float64) | 1.041 | 0.296 | 0.381 | 0.622 |
| 512x140 | Analytical NumPy (float64) | 0.051 | 0.012 | 0.051 | 0.000 |
| 512x140 | PyTorch Total (float64) | 0.174 | 0.010 | 0.060 | 0.113 |
| 2048x140 | Autodiff Total (float64) | 1.690 | 0.902 | 0.545 | 1.096 |
| 2048x140 | Analytical NumPy (float64) | 0.115 | 0.005 | 0.115 | 0.000 |
| 2048x140 | PyTorch Total (float64) | 0.339 | 0.184 | 0.122 | 0.217 |
| 4096x140 | Autodiff Total (float64) | 3.846 | 0.676 | 1.262 | 2.584 |
| 4096x140 | Analytical NumPy (float64) | 0.326 | 0.062 | 0.326 | 0.000 |
| 4096x140 | PyTorch Total (float64) | 0.562 | 0.153 | 0.225 | 0.313 |

## Memory & Graph Release Verification

| Shape | Implementation | Peak Python-Traced (KB) | Graph Released After `del` |
|---|---|---:|:---:|
| 128x32 | Custom Autodiff (float64) | 153.80 | True |
| 128x32 | PyTorch Autograd (float64) | 1.51 | True |
| 512x140 | Custom Autodiff (float64) | 1303.49 | True |
| 512x140 | PyTorch Autograd (float64) | 1.51 | True |
| 2048x140 | Custom Autodiff (float64) | 4770.74 | True |
| 2048x140 | PyTorch Autograd (float64) | 1.51 | True |
| 4096x140 | Custom Autodiff (float64) | 9395.57 | True |
| 4096x140 | PyTorch Autograd (float64) | 1.51 | True |

## Optimizer Adapter Parity

| Optimizer | Steps | Final Param Max |Diff| |
|---|---:|---:|
| GradientDescent | 40 | 0.000e+00 |
| Momentum | 40 | 0.000e+00 |
| RMSProp | 40 | 0.000e+00 |
| Adam | 40 | 0.000e+00 |

## Explicit Limitations & Scope
- Custom Tensor engine runs strictly in `float64` on CPU and is designed for educational verification and Task 09 MLP reuse.
- Higher-order differentiation (`create_graph=True`), GPU execution, and neural-network Module abstractions are excluded from Task 08.
- `memory-benchmark.csv` reports Python `tracemalloc` allocations alongside OS RSS deltas; native C++ PyTorch buffers do not appear inside Python `tracemalloc`.
- Generated figures: **17** PNG plots saved under `figures/`.
