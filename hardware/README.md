# Head-to-head inference benchmark

Run hardware/benchmark.command in the existing Titan checkout on the M5. It attempts both tests independently. The Linux step uses the SSH alias you set in TITAN_LINUX_HOST with batch authentication. It sends seven Python source files into a temporary directory, runs the comparison and removes that directory on exit. The remote Python 3 environment needs torch and clang++ on PATH. For a different native Linux machine with the source tree, run OMP_NUM_THREADS=1 python3 hardware/compare.py linux > linux.json there.

Metal requires Xcode command-line tools, a visible GPU and an MPS-capable PyTorch installation in .venv. For a fresh checkout create .venv and install torch and numpy. Run bash hardware/run.sh metal to run only the GPU test. For the remote test alone use bash hardware/run.sh linux.

Results in hardware/metal.json and hardware/linux.json are replaced only after successful completion. The console shows model, batch, input width, output width, Titan median microseconds, PyTorch median microseconds and PyTorch time divided by Titan time. Values above one favor Titan. The six cases use eager PyTorch and Titan O2, FP32, 10 warmups and 100 alternating-order paired calls per case. GPU timings include host input and host output with synchronization. Titan device-only times are supplemental. CPU tests use one PyTorch thread. Builds, weight upload and accuracy checks are outside timed intervals. Every output is checked against CPU PyTorch.

The included cpu.json is a Darwin CPU harness check with Titan O2, which was slower on all six cases. Neither target produced measurements. See attempt.log for the device and network failures. No ECG inputs or trained models are needed.

## Terminal-only workflow

Run ./hardware/benchmark.command from the project. Console output is mirrored to hardware/session.log. Successful measurements from this invocation appear in hardware/latest.md. The launcher returns nonzero if either physical target fails. When the SSH test fails, the launcher tries Docker Desktop's local ARM64 Linux VM. This may download the Python base image, Clang and CPU PyTorch. Only benchmark sources enter the Docker build. The test container has no network and is removed when it exits. VM measurements are saved separately as hardware/linux-vm.json. The VM uses ARM64 instructions but does not measure the remote Linux host. Old reports remain if no target succeeds, so verify timestamps.

## December 22 measurements

The Metal samples came from the local Mac Terminal run. The original Docker stdin error was corrected by using a temporary build directory containing only the benchmark sources and Dockerfile. Both ARM64 VM runs passed, with the same winners across all cases. linux-first.json contains the first run and linux-vm.json the cached repeat used for reporting. The SSH target remained unreachable. Run .venv/bin/python hardware/report.py to check sample counts and medians and regenerate the paired HTML from the saved Metal and VM files. The Dockerfile installs current packages, so future versions may differ. See linux-packages.txt for this run.
