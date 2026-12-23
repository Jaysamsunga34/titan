# Large batches

Linux ARM64 O2 now chooses (16, True, 6) for large dense workloads with at least 256 rows and 128 input features. For an explicit choice, use titan.compile(net, (x,), opt_level=2, schedule=(16, True, 6)). The reference schedule is (16, True, 4). The development sweep used batches 384, 641 and 896. profile.log, unroll.log and cache.log preserve the successive measurements. The study uses six different shapes and two model types. Few-percent differences are sensitive to load, especially on a VM.

The explicit fast GPU target is titan.compile(net, (x,), target="metal_dense", opt_level=2). It supports biased Linear-ReLU and Linear-ReLU-Linear with an input residual. The metal target automatically selects this path for eligible large shapes as described in FINAL.md. The metal_tiled target forces the original shader path. The prior M5 run at 528 × 512 × 544 spent 464 of 888 µs and 941 of 1449 µs inside the GPU command buffer for linear and residual respectively. The new path uses MPSMatrixMultiplication, encodes postprocessing in the same command buffer and eliminates the terminal copy shader. Both paths include input and output transfers. The PyTorch MPS result returns synchronously to CPU.

Run from the project root with a .venv containing torch and numpy. On the M5 use ./large/gpu.command in Terminal. It stores samples and regenerates the report. For Linux use Docker Desktop with the desktop-linux context, then run the commands below. The first invocation can build the ARM64 image. Use the original saved JSON files to inspect the measured runs before overwriting them.

    bash large/linux.sh profile.py
    bash large/linux.sh test_panels.py
    bash large/linux.sh study.py linux > large/linux.json
    bash large/linux.sh study.py linux > large/repeat.json
    .venv/bin/python large/report.py
    make dashboard

The JSON us arrays are ordered original Titan, new Titan and PyTorch. GPU device arrays are original and new Titan. Times are microseconds. Results exclude setup, compilation and packing. The two Linux runs use the same seed and shapes to assess timing variability.

## Measured results

On the M5, optimized end-to-end latency was lower in all 12 comparisons with PyTorch MPS. GPU command-buffer time for the largest residual model fell from 3135.9 to 704.9 µs, while total call latency fell from 3559.6 to 1169.6 µs. Host transfers and synchronization still contribute substantial time. On Linux, the 704-row linear case changed winner on repeat, so treat small margins as near ties. The PyTorch CPU and MPS versions differ. Compare within each platform.
