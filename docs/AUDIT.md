# Titan audit · December 2026

## Code and release

- The compiler could silently omit model hooks when using FX. It now rejects local forward hooks, pre-hooks and per-instance forward replacements before lowering. Use an explicit module for computations the compiler should preserve.
- Unknown pass names, empty schedules, non-integer optimization levels, invalid schedule field types and negative memory limits now fail before compilation.
- The old release builder walked local directories and could include ignored logs or private scratch files. The builder now limits sources to Git’s file inventory or the extracted distribution manifest, plus the named dashboard and audit assets. It excludes nested archives, private data, links and local logs except published study logs. The generated archive still runs the native demo after extraction and checks the file hashes.
- There is no selected project-wide license. The PTB-XL attribution and license cover that dataset. The repository owner should choose terms for the software before promising redistribution rights.

## Experience and reporting

Open index.html offline. A single page brings together the large-batch study and ECG evaluation. Model and platform filters drive the headline numbers, chart, table and CSV download. Linux repeats are independent selections. A 1× line marks equal time. The chart compares different matrix dimensions, so changing batch is not an isolated intervention.

To regenerate, run make dashboard. The generator needs only Python's standard library. The dashboard consistency test validates generated output against current source JSON. To exercise controls with Node 20, install jsdom 24 into an isolated directory and run the following from the project root.

    npm install --prefix build/web-test --no-audit --no-fund jsdom@24
    NODE_PATH="$PWD/build/web-test/node_modules" node web/test.cjs

## Evidence and boundaries

The earlier strict verification passed live M5 and ARM64 Linux checks. The audit replay passed 22 unit tests, 153 randomized comparisons, 80 host panel checks, standalone fixtures, report regeneration and the patient-disjoint PTB-XL replay. This session had no visible MPS device or Docker daemon. Live checks were skipped and no benchmark samples were replaced. Dashboard interactions and CSV row counts passed in a DOM harness for all 18 filter combinations. A visual browser inspection remains unconfirmed because browser processes could not launch here.

This is a code and release review, not independent security certification or clinical validation. Benchmark results describe the measured hardware, workloads, precision, thread budgets and library versions. The VM uses the same chip as macOS. CSV values are workload medians. Raw samples remain under large/.
