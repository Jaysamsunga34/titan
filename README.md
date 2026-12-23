# Titan

A neural network inference compiler for Apple Silicon and ARM64 Linux. Titan lowers fixed-shape PyTorch graphs to CPU or Metal programs. A separate native runtime serves dense and convolutional networks without Python or PyTorch.

**[Benchmark dashboard](index.html)** · [Setup and hardware support](FINAL.md) · [How it works](docs/LEARN_TITAN.md) · [Audit](docs/AUDIT.md)

## Explore the results

Download the repository and open `index.html` in a browser. The dashboard works offline and needs no installation. Switch between Metal and the two Linux runs, select a batch, or export the filtered medians as CSV. GitHub’s file viewer shows the HTML source.

| FP32 workload study | Lower median latency | Geometric mean speedup vs PyTorch |
|---|---:|---:|
| Apple M5 GPU | 12/12 | 1.317× |
| ARM64 Linux CPU, Docker Desktop | 11/12 | 1.019× |
| Same Linux VM, repeat | 12/12 | 1.024× |

Each case compares identical inputs and weights across 60 warm calls per engine. Timings include CPU input and output transfers and exclude compilation. The narrow CPU advantage changed direction in one case. See [raw results and reproduction](large/README.md).

## Run the native demo

On an Apple M5 running macOS 27, run the locally signed classifier from the repository root.

```sh
./release/Titan/demo.command
```

The included five digit examples should return `3 2 5 7 1`. The native demo requires no local compiler.

## Develop on macOS

Install uv and Apple Command Line Tools. Setup creates a local Python 3.11 environment.

```sh
make setup
make demo
make verify
```

Verification prints skipped checks. For strict verification use `./verify.command` with Metal access, the cached Docker image and local PTB-XL data. [Full prerequisites](FINAL.md) · [ECG data setup](EXTENDED.md)

## API

    import titan, torch
    from torch import nn
    net = nn.Sequential(nn.Linear(3, 2), nn.ReLU()).eval()
    x = torch.randn(2, 3)
    program = titan.compile(net, (x,), opt_level=2, max_scratch=4096)
    print(program.explain())
    print(program(x))
    print(program.source.read_text())

Use trusted local, pure eval models with one contiguous CPU float32 matrix and no input gradients. Weights are snapshots. Recompile after changing them. Supported FX patterns include Linear with optional bias, module ReLU, torch.relu, matrix products, equal-shape addition and a trailing vector. The dense compiler expects fixed shapes and excludes training, in-place operations, hooks and custom tracing. Use the standalone runtime for CNNs. Unsupported nodes raise errors. Never modify a bound tensor or resize its storage during execution. Treat build/ as trusted executable code.

## Project guide

- [Compiler and tuning](docs/EXPERIMENTS.md) covers O0–O3, schedule search and ablations. Learned ranking has no demonstrated universal advantage.
- [Large batches](large/README.md) describes automatic Metal routing, the CPU panel kernel and replay commands. [Schedule transfer](large/transfer.md) compares both operating systems on one M5.
- [Standalone inference](standalone/README.md) covers CPU deployment. [Static INT8](standalone/v4/README.md) describes calibration, pooling and residuals.
- [PTB-XL research](EXTENDED.md) covers patient-disjoint ECG evaluation. Static INT8 changed 83 of 10,990 threshold decisions. This is an internal research benchmark.
- [Deployment](deployment/README.md) documents the separate M5 Python wheel.

Run `make dashboard` after updating measurements. Run `make dist` to build and check the distribution. Only use trusted models and native artifacts.
