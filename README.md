# Titan · integrated release

Titan compiles fixed-shape neural networks into native CPU or Metal inference programs. Its separate standalone runtime runs dense and convolutional models without importing Python or PyTorch. This distribution combines the original five milestones with the deployment, ECG and large-batch studies.

## First minute on Apple M5

Run these commands inside the extracted Titan directory. The native classifier requires macOS 27 on Apple M5 and no developer environment.

    ./release/Titan/demo.command

The expected predictions are 3, 2, 5, 7 and 1. The demonstration uses bundled digit inputs. The Mac binaries are locally signed and unnotarized.

For development, use Apple Command Line Tools, uv and Python 3.11. The working installation in Downloads/titan already has its environment.

    make setup
    make demo
    make verify

The verification suite checks the native runtime, compiler, saved results and any available live targets. It prints every skipped check. Use **./verify.command** (runs make verify-live and saves build/verification-live.log) in a GPU-enabled Terminal for strict verification. That command also requires Docker Desktop with the existing titan-local-benchmark:arm64 image and the local PTB-XL files. It fails if any live test is skipped. On a fresh installation, bash hardware/local-linux.sh prepares the image and EXTENDED.md explains ECG setup. Patient records are excluded from the archive.

## Choosing the execution path

| Workload | Entry point |
|---|---|
| CPU dense, FP32 | titan.compile(net, (x,), opt_level=2) |
| Empirical tuning or reusable M5 kernels | opt_level=3 |
| M5 Metal, FP32 | target="metal", opt_level=2 |
| Explicit GPU variants | target="metal_tiled" or target="metal_dense", opt_level=2 |
| Standalone convolution or INT8 | standalone/export_cnn.py and standalone/titan |

At O2, Metal selects MPS matrix products with custom postprocessing for supported biased Linear-ReLU and two-layer input-residual graphs starting at 448 rows and 384 input and hidden features. Other supported graphs use generated tiled shaders. The thresholds are heuristics derived from tested workload sizes. Inputs and outputs are CPU tensors. Unsupported graphs fail explicitly. Models must be in evaluation mode. Recompile after changing weights. Use only trusted artifacts.

## Measurements and limits

* [Large batches](large/report.html) covers twelve FP32 cases. The optimized M5 GPU path achieved 1.317× geometric mean speedup over eager PyTorch MPS. The Linux CPU achieved 1.019× and 1.024× in two runs. Linux ran in Docker Desktop on the same M5. Small CPU margins can reverse.
* [Schedule transfer](large/transfer.md) compares four schedules across macOS and Linux. Seven of twelve winners transferred. Run the two versions of large/transfer.py per docs/EXPERIMENTS.md.
* [Compiler study](results/report.html) and [larger search study](research/report.html) include the search baselines. [Deployment](deployment/report.html) covers the separate desktop wheel. [Static quantization](standalone/v4/report.html) includes losses as well as gains.
* [ECG research](study.html) covers a patient-disjoint PTB-XL evaluation. FP32 macro AUROC was 0.914727 and static INT8 scored 0.914475. Static INT8 changed 83 of 10,990 threshold decisions. This internal benchmark does not establish clinical utility.
* [Reading guide](docs/LEARN_TITAN.md), [experiments](docs/EXPERIMENTS.md) and [interview questions](docs/INTERVIEW.md) accompany the source.

The paths have separate capabilities. GPU acceleration is for dense FP32 graphs. The CNN runtime is CPU-only. The Mac wheel and native executable target the M5. Bare-metal Linux, other chips and CUDA have no reported results.

## Distribution

Run make dist from the development checkout to rebuild the original native distribution, run integrated checks and assemble build/Titan-complete.zip. The complete archive includes a SHA-256 inventory for checking files immediately after extraction. For a changed checkout, regenerate the archive with python bundle.py after testing. The native-only archive is release/Titan-M5.zip. Source and build products are local. Nothing has been published.


---

## Historical CPU notes

See [large-batch kernels and reproduction instructions](large/README.md) and [measured M5 and ARM64 results](large/report.html).

See [the research extension](EXTENDED.md) for the latest Metal, Linux and PTB-XL work. Earlier status entries below describe the CPU release.
 
# Titan 1.0 · Apple M5 CPU inference

Run ./release/Titan/demo.command for a ready-to-use native classifier. Read [the release guide](RELEASE.md) for the complete distribution, commands, measurements and limits. Run make release to rebuild the verified native archive. The sections below retain earlier experiments.

## Standalone inference without PyTorch

See standalone/README.md for the native command and offline export. The executable links only macOS libSystem. Run standalone/titan standalone/model.titan standalone/input.f32 > prediction.f32 from this directory. See standalone/report.html for first launch and warm results. The Python wheel below remains available separately.

## Compiler-free M5 inference

See deployment/README.md for offline installation of the cp311 wheel and deployment/report.html for first-install, subsequent process and warm results. The wheel targets CPython 3.11 on Apple M5, macOS 27+ with PyTorch installed. Use import titan_m5 as titan. Run make wheel-test to verify the packaged release. No local compiler is needed for wheel inference. The rest of this document describes the source compiler.

On 15 new workloads the wheel achieved 1.50× geometric mean warm speedup over eager PyTorch. A new installation still incurred about 40 ms additional median launch-to-result time. The wheel includes a precompiled Python module, readable source and the native library.

## Earlier startup and warm inference

Open startup/report.html for the new benchmark, startup/comparison.csv for full results and startup/README.md for details. Run make setup to build the shared SME kernel once. O3 reuses it for eligible linear layers and two-layer ReLU networks, including input residuals, across previously unseen shapes. Set retune=True for the earlier O3 schedule selection policy. The new targets are make startup-bench and make startup-report.

The prepared installation took 1.666 ms median to first result after import. Across 15 new workloads, warm throughput was 1.505× eager PyTorch and 1.003× the prior O3. Eager still has the lower first-call latency. See the report for cold build costs and time to break even.

## Previous M5 results

Open performance/report.html and performance/README.md. On this M5, O3 beat single-thread eager PyTorch on all 21 final cases across seven new shapes, with a geometric mean warm speedup of 1.48×. The median observed setup cost was 584 ms. These results apply to the tested synthetic workload and exclude compilation from warm timings. See performance/comparison.csv for setup and break-even details.

Run make profile-cpu, make gap-bench, make residual-check and make gap-report in order in a separate copy to preserve the recorded measurements. Use opt_level=3 to enable the checked SME candidate. The new kernel is hardware-specific and uses FP32 fused outer products.

## Earlier results

Open research/report.html for the larger study and fresh-shape evaluation. See research/README.md for reproducible commands and limitations. On 15 unseen workloads with batch sizes 32–128 the new O3 was 2.09× faster than the previous O3 by geometric mean. Eager PyTorch remained faster on these larger workloads.

## First minute

On this Mac, open Terminal and run

    cd ~/Downloads/titan
    make setup
    make demo
    make test
    open startup/report.html

A fresh copy needs uv, Python 3.11, Make and Clang with C++17 support. Setup uses a local .venv and pins torch 2.15.0 and numpy 2.4.6. The existing environment uses cached wheels. ARM64 Linux was tested in Docker Desktop. The demo works before training using a checked heuristic. First compiles take longer.

    make extended sanitize
    make tune-smoke
    make bench
    make ablate report

The last three lines regenerate the study, measurements and self-contained report. They replace files in results/. Run sequentially on an idle laptop. Generated libraries and the Inductor cache live under build/. Stop active processes before clearing that directory.

## API

    import titan, torch
    from torch import nn
    net = nn.Sequential(nn.Linear(3, 2), nn.ReLU()).eval()
    x = torch.randn(2, 3)
    program = titan.compile(net, (x,), opt_level=2, max_scratch=4096)
    print(program.explain())
    print(program(x))
    print(program.source.read_text())

Use trusted local, pure eval models with one contiguous CPU float32 matrix and no input gradients. Weights are snapshots. Recompile after changing them. Supported FX patterns include Linear with optional bias, module ReLU, torch.relu, matrix products, equal-shape addition and a trailing vector. No dynamic shapes, training, in-place mutations, hooks, custom tracing behavior, GPU or convolution. Unsupported nodes raise errors. Never modify a bound tensor or resize its storage during execution. Treat build/ as trusted executable code.

## Reading the implementation

1. demo.py shows input preparation and correctness checks.
2. titan.py selects passes and schedules. ir.py captures FX into verified Value records, folds small adds and activations, drops dead work, fuses single-use patterns and plans 64-byte scratch offsets.
3. backend.py emits scalar or tiled C++ and calls Clang. A shared library receives pointers via ctypes. PyTorch owns memory. Only generated loops execute model math on a compiled call.
4. tuning.py measures schedules and learns a ridge predictor. bench.py interleaves end-to-end and prebound measurements.

O0 emits separate loops. O1 runs the graph passes and reuses storage. O2 adds width-16 tiling and packs linear weights once. Eligible batches of at least 16 use four-row blocks. O3 prefers research/ridge6.json and uses a hybrid shortlist for large batches, with heuristic ordering if training is unavailable. A schedule triple such as (24, True, 4) specifies columns, packing and rows. The original two-element interface remains valid. Use disable=['fuse'] or another pass name (dead, fold, reuse) to isolate changes. schedule=(0, False) selects scalar loops with original layout.

On the Apple M5 pilot, batch-8 residual latency was 11.52 µs at O3 versus 12.90 µs eager. At batch 32 the same model took 24.10 µs versus 10.92 µs. The learned ranking has no demonstrated general advantage.

Read docs/LEARN_TITAN.md, docs/EXPERIMENTS.md and docs/INTERVIEW.md. PROGRESS.md records verification. docs/ROADMAP.md preserves follow-up ideas.
