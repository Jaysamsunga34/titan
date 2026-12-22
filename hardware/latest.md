# Titan paired inference

Median wall time in microseconds, with input and output on CPU. Speedup is PyTorch time divided by Titan time. Each result uses 100 paired calls after 10 warmups.

## metal

macOS-27.2.1-arm64-arm-64bit · PyTorch 2.15.0

| Model | Batch × input × hidden | Titan | PyTorch | Speedup | Max abs. error vs CPU |
|---|---|---:|---:|---:|---:|
| linear | 41 × 79 × 127 | 180.29 | 345.42 | 1.916× | 5.36e-07 |
| residual | 41 × 79 × 127 | 171.46 | 356.08 | 2.077× | 4.77e-07 |
| linear | 144 × 272 × 496 | 242.19 | 368.75 | 1.523× | 1.01e-06 |
| residual | 144 × 272 × 496 | 304.25 | 406.27 | 1.335× | 5.96e-07 |
| linear | 528 × 512 × 544 | 887.77 | 709.94 | 0.800× | 1.31e-06 |
| residual | 528 × 512 × 544 | 1448.77 | 885.96 | 0.612× | 9.54e-07 |

## Docker Desktop ARM64 Linux VM

Linux-7.0.14-linuxkit-aarch64-with-glibc2.41 · PyTorch 2.16.0+cpu

| Model | Batch × input × hidden | Titan | PyTorch | Speedup | Max abs. error vs CPU |
|---|---|---:|---:|---:|---:|
| linear | 41 × 79 × 127 | 17.21 | 25.42 | 1.477× | 6.56e-07 |
| residual | 41 × 79 × 127 | 30.54 | 49.38 | 1.617× | 4.77e-07 |
| linear | 144 × 272 × 496 | 612.81 | 351.65 | 0.574× | 1.19e-06 |
| residual | 144 × 272 × 496 | 1197.92 | 687.52 | 0.574× | 7.15e-07 |
| linear | 528 × 512 × 544 | 4498.96 | 2287.12 | 0.508× | 1.43e-06 |
| residual | 528 × 512 × 544 | 8873.67 | 4600.40 | 0.518× | 9.54e-07 |
