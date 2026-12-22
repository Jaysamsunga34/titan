# Large study and fresh-shape evaluation

Open report.html for all rows. summary.csv contains the same holdout medians and speedups. Raw samples and setup times are in holdout.jsonl. Timings are specific to one Apple M5 on macOS, one Torch CPU thread and single-thread generated code.

## Experiment 1 · scale up the pilot

The large/ directory freezes the previous compiler. Its results/ directory contains 120 schedule measurements, 720 policy evaluations and 72 independent schedule rechecks. Six linear training triples and ten random seeds replace three of each. Training collection plus fit took 18.55 s. The original three held-out triples for linear and MLP are unchanged. Repetition here measures stability on familiar workloads. It cannot establish generalization to new shapes. Some compiler development ran concurrently with the original sweep, so treat timing differences cautiously.

For a four-candidate cap, median checked regret was 0% ridge, 89.9% random and 291.3% fixed. At eight and at 25 ms with cached artifacts all three medians were zero. Deterministic policies repeat across seeds. Individual results and loss cases remain in large/results/checked.jsonl. The ridge file copied to ridge6.json is frozen for the updated O3 selector. The pilot results directory is separate.

## Experiment 2 · fresh held-out workloads

develop.py explored five development triples. The block shapes and selector were fixed before holdout.py ran. Each new triple uses a linear layer, two-layer ReLU network and residual version. Input width is K, hidden width N and output width K for the two-layer networks. None of the six triples was in the pilot, larger study or development set. The batch-8 cases control for the unchanged small-batch kernel. The other batches are 32, 33, 64, 96 and 128.

Old O2 requests the previous packed width-16 loop explicitly. Old O3 uses the frozen selection routine and pilot model via the compatible Program interface. New O2 uses four rows by 16 columns for eligible linear graphs. O3 keeps a four-candidate budget. It times 4×16, 4×24, the original heuristic and the highest-ranked remaining original schedule. Only that last choice comes from ridge on large batches. New schedules use a Clang four-float vector, pack K by N with up to three zeros per row, and handle partial rows and columns separately. The reduction order and contraction flags are unchanged. On this Mac generated assembly included fmul.4s and fadd.4s.

Each case shares exact weights and input across methods. Seed 841 controls weights and timing order. After all programs were built and frozen, three randomized rounds each used 20 warmups and 100 timed calls per method. Timings cover validation, fresh buffers, dispatch and native execution. Search and setup are recorded separately from warm latency. Three round medians are reduced by median, then ratios by geometric mean across workloads. This is a warm execution comparison, not an equal wall-time tuning contest. A single set of weights per workload, cache state and CPU frequency limit inference. O3 changes training, candidate set and measurement order simultaneously, so its gains cannot be attributed to learning alone.

O2 improved all 15 larger cases by 3.06× in geometric mean. O3 improved 14 by 2.09× overall. Linear 32×96×192 slipped from 20.31 to 20.62 µs. Eager was faster on all 15. Maximum absolute error across the fresh evaluation was 7.16e-7 rounded up. All candidates passed atol 1e-5, rtol 1e-4. The scratch counter excludes packed constants and stack arrays.

## Reproduce from the project root

    make setup
    make test extended check-block
    make study-large
    make holdout
    make research-report

The last three targets replace the corresponding research outputs. Use a fresh copy for new runs. Existing winner caches can skip search. The original pilot model lives in results/ridge.json. Running tune-smoke retrains that file. Archive it before a new pilot if you need the same baseline. A different platform invalidates model compatibility. Refit both models locally for cross-machine tests.
