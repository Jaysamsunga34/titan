# Closing the CPU gap on Apple M5

Open report.html for the final results. All latency numbers are local warm measurements on one machine. Run these targets sequentially from the root in a fresh copy to avoid replacing the archived measurements.

    make setup test
    make profile-cpu
    make gap-bench
    make residual-check
    make gap-report

The first setup creates or checks the local Python environment. The matrix-extension path requires Apple Silicon, Clang with arm_sme.h, and 512-bit streaming vectors. The cached availability check compiles a small local probe. Unsupported targets keep the portable O3 shortlist. The residual ablation explicitly needs SME hardware. The test suite checks the disabled path as well.

## Development and evaluation boundaries

1. profile_cpu.py times the previous packed four-row schedule on three already-used linear shapes. It measures end-to-end, bound, binding-only and standalone copy medians over 200 shuffled rounds. The 128 × 256 × 256 native path accounts for about 99% of end-to-end latency. Component medians are independent and do not sum exactly. This is timing-based profiling, without hardware counter attribution.
2. try_sme.py checks new math on existing development shapes. dev2.log and panel2.log are warm diagnostics in ns. The alternative packed-panel experiment was inconsistent across shapes, so the final implementation retains a padded row-major weight transpose.
3. fresh.jsonl and round1/ preserve the first 21-case campaign. It exposed residual-add overhead. Those shapes became development cases. residual_check.py runs a paired comparison on that set using the first and updated emitters. It also checks for FMOPA in Clang assembly.
4. final.jsonl contains the independent final campaign. gap_bench.py fixes seven fresh triples before measuring. Shapes include aligned and irregular dimensions. Each triple is shared by three model families. The 21 rows are correlated within triples. The repeat runs assess timing variation on fixed inputs and are not independent training or test examples. comparison.csv reports every case.
5. before/ stores the prior source snapshot. The comparison uses that O3 selector, the same trained ridge weights and the common compatible non-SME emitter. Speedup is baseline time divided by current time. Setup includes any cache reuse, compiler and tuning costs, so break-even estimates depend on this run. All timings exclude the Python process startup and module import. PyTorch here means eager CPU inference. No claims about torch.compile, GPU or other hardware follow.

## Implementation

O2 remains a portable reference. O3 adds one SME candidate within its four-choice limit for eligible linear graphs at batch 32 or larger. The new choice is a hardware rule. The older ridge model ranks legacy candidates and did not learn the matrix instructions. Schedules are checked before timing. An invalid numeric candidate or a scratch overrun is rejected. The runtime never substitutes eager computation for a compiled call.

sme.py emits a 32-row input panel. ZA vertical loads and horizontal stores transpose activations; 32 × K extra floats are included in the scratch limit. Frozen weights use a padded multiple of 32 columns. Four 16 × 16 tiles accumulate FP32 outer products. Predicates guard partial blocks. Bias and activation wait until the reduction is finished. For an immediate terminal matrix result plus the original input, matching shapes and adjacency prevent using an intermediate with other consumers. Output stores avoid the final copy. The conservative scratch plan still reserves the original last output slot. Fused matrix accumulation can round differently from scalar multiply and add. The full numerical checks retain atol 1e-5 and rtol 1e-4.

Use titan.compile(net, (x,), opt_level=3) on a trusted eval model. program.schedule reports (32, True, 32) for the SME winner. The source and command are saved under build/. The current implementation specializes for this Mac's streaming width. The previous portable paths, historical results and original study remain available.
