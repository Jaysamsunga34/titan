## December 22 · OS transfer

From the project root, after setup, run .venv/bin/python large/transfer.py > large/darwin-transfer.json and bash large/linux.sh transfer.py > large/linux-transfer.json, then .venv/bin/python large/transfer_report.py. See [rank transfer](../large/transfer.md) for method and limitations. The [large-batch protocol](../large/README.md) documents the separate holdout timing study.

# Experiment log · Apple M5, 24 GB

Can a model trained on disjoint shapes find a faster legal schedule than a fixed ordering or seeded random permutation under the same budget? This is a pilot of established techniques including fusion, tiling, packing and learned cost ranking. It establishes no new general performance result.

## Reproduction

    make setup
    make test extended sanitize
    make tune-smoke
    make bench ablate report

For a larger run, use the following instead of tune-smoke. It replaces result files. The larger study is pending.

    .venv/bin/python tuning.py --groups 6 --seeds 10 --trials 120 --seconds 300 --mb 300 --wall_ms 25 --scratch 1048576
    .venv/bin/python recheck.py
    make report

Limits are checked between trials and include existing build files for the decimal MB cap. A running compilation can overrun. A scratch rejection stops this search because the fixed layout must fit. Disabling fusion can increase memory. Run recheck only after a complete sweep. The study seeds model creation at 17 and replays creation in the same order.

## Correctness

extended.py tests seeds 0–50 at O0–O2 and batches 1, 8, 32. It includes zeros, a large negative input and bias-free layers. Float32 close thresholds are atol 1e-5 and rtol 1e-4. Worst absolute error was 3.8147e-6. Worst |error| / max(|reference|, 1e-5) was 0.000692. The absolute term matters near zero. test_titan.py exercises fan-out, frozen constants, cache repair, concurrent calls, unsupported operators and individual passes. sanitize.py builds an ASan and UBSan standalone shared-value test. All measured candidates are checked before timing.

## Timing

results/bench.jsonl contains 200 monotonic nanosecond samples after 30 warmups in shuffled order, split-half medians, p95, examples per second and environment. Compare methods within a row group. Linear is 64 → 128. MLP adds ReLU and 128 → 64. Residual adds the input. All share weights within each group, with one PyTorch thread and single-thread generated loops. Inductor first_ms includes first invocation. A prebound native call includes ctypes and the emitted output copy. End-to-end also validates and allocates. Build time on a hit is cache handling. Loader timing can be warm. Setup includes tracing, packing, loading and any search, so never sum the overlapping fields. Break-even is floor(setup / positive per-call savings) + 1. Speedup is eager median / method median.

results/ablate.jsonl pairs individual switches with IR, code, planned bytes and warm medians. On one tiny MLP, reuse reduced 1,216 bytes to 1,088 but latency rose from 2,542 to 6,000 ns. Separate variant timing is vulnerable to CPU frequency changes. Repeat before attributing a cause. Scratch excludes output, parameters, tile stack arrays and process memory.

## Ranking

results/trials.jsonl records actual native medians, validation errors and costs. Training used linear shapes (1,37,53), (8,64,128), (32,31,17), where triples mean batch, input width, output width. The distinct test groups were (8,47,73), (1,59,41), (32,79,101). A separate MLP transfer evaluation uses only held-out groups. All preprocessing and ridge fitting use training rows only. Training and initial fit took 9.61 s including compilation. The schedule features interact one-hot choices with log-transformed dimensions, work, bytes, tile footprint, remainder and fused activation. results/ridge.json holds training statistics and coefficients.

The eight choices combine scalar or widths 8/16/32 with original or packed weights. MLP doubles this with fusion off. The predictor ranks fused variants first and appends unfused variants in the same order because training lacks unfused MLP labels. The heuristic starts at packed 16 then uses fixed enumeration. Random uses seeds 0, 1, 2. Deduplication uses generated code. O3 itself searches only the optimized graph. The offline study explores more variants.

results/policies.jsonl records rankings, selected schedules and independent first remeasurements. Caps 1/4/8 replay shared candidate labels and sum observed trial costs with ranking. Wall trials perform fresh compile requests against populated caches under 15 ms including ranking and correctness. Overruns are excluded from selection. One ridge wall trial had no completed candidate and is omitted from latency medians. This does not measure cold wall search.

Initial timing varied sharply. results/recheck.jsonl interleaves all candidates for 300 measurements after 30 warmups with seed 391. results/checked.jsonl evaluates frozen choices on that sweep. Regret is chosen median / exhaustive minimum − 1. check_speedup uses the fixed heuristic as baseline. The three seeds repeat deterministic policies, so these are six distinct test workloads.

For (8,47,73) linear, ridge ranked 16 unpacked, 16 packed, 32 packed, 8 packed, 32 unpacked, 8 unpacked, scalar unpacked, scalar packed. All eight max errors were 2.98e-7. Checked one-choice times were 6.25 µs ridge, 5.125 µs heuristic and 3.438 µs random seed 0. Packed 32 won at 1.208 µs and ridge found it within four trials. Across workloads and seeds, median checked regrets at four were 0% ridge, 282.7% heuristic and 118.8% random. At eight all three medians reached zero. These medians hide losses. Only three training shapes, runtime noise, compiler specialization, limited candidate diversity and unmodeled cache effects make generalization uncertain. No energy or SIMD claims.
