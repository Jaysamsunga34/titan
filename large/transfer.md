# Schedule transfer on Apple M5

The two systems use the same M5 processor. Linux runs inside Docker Desktop. For each FP32 shape and model, rank four schedules by median latency on the source OS and score that winner on the other OS. Each schedule receives five warmups and 28 measurements in randomized order. Regret is target latency divided by the best target median minus one. This measures OS and toolchain transfer on known shapes. It does not establish new-shape or different-chip generalization.

## Darwin → Linux

Matched 7/12 winners. Median regret 0.00%, worst 2.81%.

| Model | Dimensions | Width, packing, rows | Target µs | Best µs | Regret |
|---|---|---|---:|---:|---:|
| linear | 73 × 97 × 137 | [16, True, 6] | 21.67 | 21.50 | 0.78% |
| residual | 73 × 97 × 137 | [12, True, 8] | 43.83 | 43.83 | 0.00% |
| linear | 168 × 251 × 321 | [16, True, 6] | 245.56 | 238.85 | 2.81% |
| residual | 168 × 251 × 321 | [12, True, 8] | 461.02 | 461.02 | 0.00% |
| linear | 288 × 320 × 448 | [12, True, 8] | 687.65 | 687.27 | 0.05% |
| residual | 288 × 320 × 448 | [16, True, 6] | 1328.44 | 1328.44 | 0.00% |
| linear | 393 × 399 × 493 | [16, True, 6] | 1240.06 | 1240.06 | 0.00% |
| residual | 393 × 399 × 493 | [16, True, 6] | 2453.46 | 2453.46 | 0.00% |
| linear | 512 × 528 × 464 | [12, True, 8] | 1966.67 | 1962.73 | 0.20% |
| residual | 512 × 528 × 464 | [12, True, 8] | 3936.33 | 3936.33 | 0.00% |
| linear | 619 × 577 × 633 | [16, True, 6] | 3530.00 | 3527.40 | 0.07% |
| residual | 619 × 577 × 633 | [12, True, 8] | 7036.17 | 7036.17 | 0.00% |

## Linux → Darwin

Matched 7/12 winners. Median regret 0.00%, worst 7.14%.

| Model | Dimensions | Width, packing, rows | Target µs | Best µs | Regret |
|---|---|---|---:|---:|---:|
| linear | 73 × 97 × 137 | [12, True, 8] | 20.94 | 19.54 | 7.14% |
| residual | 73 × 97 × 137 | [12, True, 8] | 85.25 | 85.25 | 0.00% |
| linear | 168 × 251 × 321 | [12, True, 8] | 328.98 | 322.33 | 2.06% |
| residual | 168 × 251 × 321 | [12, True, 8] | 493.29 | 493.29 | 0.00% |
| linear | 288 × 320 × 448 | [16, True, 6] | 670.00 | 665.29 | 0.71% |
| residual | 288 × 320 × 448 | [16, True, 6] | 1286.29 | 1286.29 | 0.00% |
| linear | 393 × 399 × 493 | [16, True, 6] | 1208.44 | 1208.44 | 0.00% |
| residual | 393 × 399 × 493 | [16, True, 6] | 2401.98 | 2401.98 | 0.00% |
| linear | 512 × 528 × 464 | [16, True, 6] | 1931.56 | 1929.58 | 0.10% |
| residual | 512 × 528 × 464 | [12, True, 8] | 3854.00 | 3854.00 | 0.00% |
| linear | 619 × 577 × 633 | [12, True, 8] | 3467.98 | 3466.33 | 0.05% |
| residual | 619 × 577 × 633 | [12, True, 8] | 7002.71 | 7002.71 | 0.00% |
