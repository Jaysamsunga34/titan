# Titan research extension

Read [the measured results](study.html). The earlier 1.0 release notes describe the CPU baseline. Run these commands from the project root with a Python environment in .venv containing PyTorch and NumPy. The original working directory already has this environment.

## Metal on macOS

Run metal/run.command in a logged-in session with Metal access and Apple developer tools. Use titan.compile(net, (x,), target="metal", opt_level=2) for static FP32 dense graphs with CPU tensor input and output. The bridge builds on demand. The benchmark checks six programs against PyTorch on changing inputs and writes metal/timings.json after all checks pass. Times cover command-buffer GPU execution, synchronous dispatch including transfers, and Titan O3 CPU inference. The later M5 runs are recorded in large/metal.json and hardware/metal.json. See large/report.html. The standalone ECG CNN is CPU only.

## Linux

On Linux with Clang and an active Python environment run sh linux/native.sh. For the recorded x86 guest on macOS use sh linux/setup.sh then sh linux/run.sh with uv, Node, curl and cpio. The setup checks the downloaded guest binaries against this run. Moving upstream kernel or BIOS files may fail verification. The guest runs generated C++ kernels against embedded host PyTorch outputs. See linux/recheck.log for the repeated run.

## ECG reproduction on Apple Silicon

From a clean checkout run the following commands. The fetcher requests portions of the versioned ZIP containing the 100 Hz signals and metadata. It creates a sparse archive, unsuitable for reading the high-resolution records.

    .venv/bin/python validation/fetch.py
    cp -n validation/models/* validation/data/
    .venv/bin/python validation/ecg.py --evaluate

To retrain and replace working checkpoints and results, omit --evaluate. The archived models remain in validation/models. Results are in validation/ecg.json. The native executable reads contiguous float32 samples in record, lead, time order and writes five logits per recording in the listed class order.

Wagner et al., [PTB-XL, a large publicly available electrocardiography dataset, version 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), PhysioNet, 2022. [CC BY 4.0](validation/PTB-XL-LICENSE.txt). We centered signals, grouped labels and trained models. No source recordings are included in the distribution. Research only.
