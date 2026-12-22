# Titan M5 packaged inference

This wheel is local to this project. It targets Apple M5 on arm64 macOS 27 or newer with CPython 3.11 and an existing PyTorch installation. Tested on macOS 27.2.1 and PyTorch 2.15.0. It includes a locally signed native library and has not been notarized or published. Other chips and Python versions are outside this release.

## Run without the compiler

In a Python 3.11 environment with PyTorch 2.15 installed, from the directory containing the wheel, use

    uv pip install --offline --no-deps ./titan_m5-0.1.0-cp311-none-macosx_27_0_arm64.whl

    import torch
    import titan_m5 as titan
    net = torch.nn.Sequential(torch.nn.Linear(64,128), torch.nn.ReLU(), torch.nn.Linear(128,64)).eval()
    x = torch.randn(32,64)
    with torch.inference_mode():
        program = titan.compile(net, (x,))
        torch.testing.assert_close(program(x), net(x), rtol=1e-4, atol=1e-5)
        print(program.explain())

From the project root, make wheel-test instead installs the existing wheel offline under build/installed and checks it on an empty executable path. This avoids changing your normal environment. The developer target make wheel rebuilds the binary on the M5 using Clang and Python 3.11. End users do not run that target.

The deployment API binds a trusted local model, packs frozen weights, validates the output, and returns a reusable program. There is no JIT or fallback compiler. PyTorch remains responsible for model capture, tensor storage, and setup validation. Titan executes the model's compiled operations with its own 512-bit streaming SME kernel. Rebind after changing weights. Supply one contiguous CPU float32 matrix with no gradients and a model in eval mode. Batch and layer output widths must be at least 32. Supported graphs are a biased Linear, two biased Linear layers with intervening ReLU, or the same network with an input residual. Unsupported requests fail explicitly. The full source project retains its broader compiler.

## Contents and reproducibility

The wheel contains kernel.dylib, kernel.cpp, a precompiled __init__.pyc and its readable source runtime.py.txt. The package checks CPU identity, kernel checksum and streaming width before inference. The checksum is an integrity check, not a publisher identity guarantee. The builder uses backend.py and reusable.py as the reference for binding and dispatch. deployment/runtime is a build input. The public API is the installed titan_m5 module.

From the project root, make wheel-study invokes the checks and regenerates the measurements. Use a copy to retain the archived results. The studies are single-thread, local, CPU float32 and use PyTorch inference mode. Paired seeds keep the inputs and weights identical. Each process ran with PATH=/nonexistent and -IB. No user site or new Python bytecode cache was used. OS disk caches and native code signature caches were not reset.

* first_install.jsonl contains one first-use pair for each of 15 cases, each with a fresh target directory and a new seed. Offline install time is separate. The operating system has seen the same binary before. This is first use of an installation on this Mac, not a factory-new computer.
* samples.jsonl contains three pairs per case on the existing installation. The script times from spawning Python to the first result marker. Model-ready timing excludes interpreter startup, torch import and model creation. The wheel's model-ready measurement includes importing titan_m5, binding, validation, and the first user call.
* Each process measures 200 warm calls after 40 warmups. The main report uses three round medians per method and workload. Speedup is eager / packaged. Break-even uses the model-ready difference divided by warm savings, rounded up, plus one call. This excludes installation and process launch. Timing variability can dominate short intervals.
* imports.jsonl isolates module import after torch over seven launches per variant. The previous source uses the archived backend and IR. The source compiler now defers compiler-version discovery. The final wheel uses a single precompiled Python module. No garbage collection settings were changed.
* first/ is archived development data only. The original wheel experiment exposed a full Python garbage collection during MLP binding. The release evaluation used distinct shapes and seeds. Use the cp311 wheel in the parent directory.
