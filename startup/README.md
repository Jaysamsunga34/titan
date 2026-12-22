# Startup campaign · Apple M5

Read report.html for the results or comparison.csv for the full precision measurements. Run from the Titan root in a copy to preserve the recorded study.

    make setup
    make test extended
    make startup-bench
    make startup-report

The benchmark requires the supported SME machine. The before/ directory freezes the previous implementation. startup_bench.py imports its compile entry point and lowerer, using the compatible runtime, tuner and native code generator. The previous model compiler starts with a private empty model cache and warm feature detection. The previous O3 setup median of 1,730 ms is specific to this run. Loading newly built libraries from temporary directories was particularly expensive. Compare the raw times, not an assumed universal compilation multiplier.

## Why the changes help

profile.log records milliseconds from a two-model diagnostic before the change. Building four shared objects and loading them dominated setup. The previous search also ran up to 300 candidate calls per workload. All eligible graphs now share one dimension-parameterized SME library with three execution branches. make setup prepares it ahead of use. An installation without the artifact builds it lazily. The active worker retains the loaded function. Fresh programs own private metadata, packed weights and bias tensors. Intermediate and panel storage is per invocation. The fast path validates against the graph interpreter before returning and performs no schedule timing. Training data and the previous learned model remain unchanged.

The common path requires O3, an input-first graph with batch at least 32, output widths of at least 32, frozen biased Linear layers, and one of three patterns. These are a linear layer, a two-layer ReLU MLP, and that MLP with a terminal input skip. Exact standard Sequential modules can lower without FX. Custom residual modules still trace via FX. Set retune=True to request the previous search policy, including its existing winner cache. Unsupported shapes, disabled feature detection, scratch conflicts and failed numerical validation keep the verified selection path. system_profiler was replaced by local hardware queries. The CPU probe is cached by hardware, OS, flags and compiler version. The cache directory is trusted executable storage.

## Protocol

The development cases in startup_dev.py came from earlier campaigns. The final five triples in startup_bench.py were held back from development and from all previous shape lists. Each generated a linear, an MLP and a residual case, seeded separately. Setup, validation and data collection used torch.inference_mode() and one CPU thread. The same weights and input were regenerated per case. No adaptive tuning on this final set.

* cold.jsonl contains 45 fresh Python processes in randomized order. Each measurement starts with the tensor, model and PyTorch ready. There is one observation per workload and condition, so individual cold timings can be noisy. Empty cache means a new private directory for the probe and the artifact. Installed means a new process loading a prepared artifact. These are application cache conditions, not a reset of the OS file cache. Import is measured separately. The extra scenario includes Titan import in the deployment cost. None includes interpreter startup, model creation, PyTorch import or package installation.
* warm.jsonl records 135 sets of 100 timed calls, after 30 warmups each. The three methods are eager PyTorch, previous O3 and current O3. Each round shuffles workload and method order. Reported latencies and nearest-rank p95 are medians across three rounds. The geometric mean of previous / current was 1.003×. Small differences in either direction should be treated as noise.
* resident.jsonl records seven independent new bindings per case in a running worker after the library is resident. First-result times include graph lowering, weights, program validation and one user invocation. The worker uses eager's warm latency as its comparison from the first call.
* Break-even is an estimate. Subtract the first eager time from the first Titan time, divide the positive difference by the warm savings per call, round up and add the first call. Total elapsed time uses the first Titan time plus the subsequent warm calls. Medians summarize individual crossovers. The installed results exclude the one-time setup build. The empty-cache column shows its impact. Results apply to continuous reuse of a frozen model with these shapes. Changing weights requires rebinding.

For future work, measure more cold repetitions and input seeds and independently test cache reuse across supported OS releases. Cold timings include host scheduling and loader variability. The new path retains full warm correctness checks at setup, and the historical benchmark scripts and reports remain available.
