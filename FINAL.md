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

Run make dist from the development checkout to rebuild the original native distribution, run integrated checks and assemble build/Titan-complete.zip. The complete archive includes a SHA-256 inventory for checking files immediately after extraction. For a changed checkout, regenerate the archive with python bundle.py after testing. The native-only archive is release/Titan-M5.zip. Open index.html for the offline dashboard. The native-only ZIP is generated locally by make release.
