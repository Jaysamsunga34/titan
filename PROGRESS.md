# Audit checkpoint · 22 December 2026

The logged-in verification passed with no skips, including automatic Metal selection. The later audit added the offline dashboard, package filtering and compiler input checks. See [audit scope](docs/AUDIT.md) for the fresh test results and environment limits. The notes below are historical.

# Integrated checkpoint · 22 December 2026

Milestones 1–5 delivered. Native release, wheel, tuning replay, standalone CNN and INT8, Linux ARM64 VM, Metal and patient-disjoint PTB-XL results are bundled. The installed project uses make verify. Full verification in the logged-in M5 Terminal uses make verify-live. The last integrated run checked 19 unit tests, 153 extended comparisons and 80 panel checks on each CPU environment. ECG replay matched. Metal samples were verified offline and the routing tests passed. The sandbox cannot dispatch Metal, so a live check of automatic selection remains. No implementation step is required before verification.

See FINAL.md for scope. Everything below is a dated development record.

See [the research extension](EXTENDED.md) for the latest Metal, Linux and PTB-XL work. Earlier status entries below describe the CPU release.
 
# Verified checkpoint · 21 December 2026

Resume with make demo test. Python 3.11.15, PyTorch 2.15.0, NumPy 2.4.6, Apple Clang 21.0.0, macOS arm64 M5.

1. Native path verified for both requested MLPs on two inputs after model deletion. Maximum errors 1.49e-7 and 5.22e-8.
2. O0–O3, verified IR, pass switches, planned scratch, packing, scalar and tiled emission tested. Six paired ablations in results/ablate.jsonl.
3. Seven unittest cases, 153 extended checks and standalone ASan/UBSan passed. Nine benchmark groups with eager, Inductor and all Titan levels. Raw timing and metadata saved.
4. Pilot complete. 96 candidate measurements, 216 policy rows, 72 independent held-out rechecks. One wall timeout. Larger study pending. See docs/EXPERIMENTS.md.
5. Ran make setup, demo, test, extended, sanitize, tune-smoke, bench, ablate and report. Added recheck.py to tune-smoke after running the sweep and ran it separately. Offline report in results/report.html. Reading guide and interview notes in docs/.

## Larger study completed
See research/README.md and research/report.html. Preserved the pilot and original compiler, ran all 120 trials and 720 policy evaluations, then measured 18 fresh workloads with 300 calls per method. O2 and O3 large-batch gains were 3.06× and 2.09× over their prior versions. Nine tests, 153 comparisons and the blocked kernel sanitizer check passed. Next investigate the gap to eager PyTorch on large aligned dimensions. Use new validation triples for any new performance claims.

## M5 matrix-extension campaign
The large-batch gap investigation above is complete. See performance/README.md and performance/report.html. Baseline profiling, two distinct 21-workload rounds and the paired residual ablation are saved. The final O3 won 21/21 vs eager PyTorch, 1.48× geometric mean on warm calls and 15.26× vs prior O3. Median setup was 583.88 ms, median estimated break-even 53,358 calls. Thirteen tests, extended comparisons, portable sanitizer check, SME assembly verification and demo passed. Some imports showed a system_profiler timeout warning. Measured setup excludes import. Next measure and reduce cold setup cost, then test more shape groups and independent input seeds.

## Reusable SME startup
The startup campaign is complete. Read startup/README.md and startup/report.html. Baseline profiling, 45 fresh processes, 105 resident bindings and 13,500 warm invocations are archived. Median first results were 582 ms empty, 1.666 ms prepared after import and 0.389 ms resident. Median break-even was 59,314, 202 and 42 calls respectively. Warm speedup was 1.505× eager, with prior O3 speed preserved. The 17 tests, 153 extended checks, demo and portable block check passed. Next investigate import overhead and repeated fresh-process variation.

## Compiler-free wheel
Deployment study complete. See deployment/README.md, report.html and comparison.csv. The cp311 wheel is for M5 macOS 27+. Measured 15 first-install pairs and 45 subsequent process pairs across five new shapes. Import after torch took 0.196 ms median, warm speedup was 1.497×. First-ever launch still trails eager by about 40 ms. The 17 tests, 153 extended checks and deployment checks passed. Next isolate native first-load cost and residual FX tracing overhead. Use fresh dimensions for further evaluation.

## Standalone M5 runtime
Native executable, fixture and report are in standalone/. PyTorch is required only for offline export and reference testing. The 15 fresh cases and three seeds per case passed. New copy / installed / eager launch medians were 38.92 / 4.67 / 375.92 ms. Warm installed speedup was 2.276× geometric mean. Native file tests and 17 project tests passed. Next compare an embedded persistent runtime to eager with repeated changing inputs, and measure actual deployment on another compatible machine.

## Persistent inference
See standalone/v2/report.html and standalone/README.md. The TITAN002 runtime adds single Conv1d/2d layers, optional ReLU, W8 storage, and framed persistent execution. Six convolution and two dense workloads, three seeds each, passed FP32 validation. Run python standalone/verify.py and python standalone/test_stream.py. Next test trained tasks and evaluate true integer kernels.

## TITAN003
Native multi-layer CNN execution, BN folding, max/average pooling and W8A8 SMOPA verified. Six new CNNs, three seeds and four inputs each. FP32 and INT8 geometric mean compute speedups vs eager were 2.15× and 1.63×. INT8 took 1.32× FP32 time with a 3.82× file-size ratio. Read standalone/v3/README.md and report.html. Next profile quantization, patch packing and output conversion individually before changing kernel schedules.

## TITAN004
Static calibration and signed-byte intermediate storage plus residual blocks and global pooling classifier heads implemented. See standalone/v4/report.html and v4/README.md. New eight-workload geometric mean compute gain over FP32 was 1.43×, with a grid-point regression. Trained digits accuracy was 358/360 in all four modes. Next isolate pointwise packing costs and evaluate scale selection on separate validation splits.

## Integrated release 1.0
make release passed, including native verification before and after archive extraction. The ready-to-run demo is release/Titan/demo.command. See RELEASE.md for the scope and evidence. All five original core milestones have working local implementations. Optional research tracks are separated from release requirements.
