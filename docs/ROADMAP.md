Current status is in [the integrated release](../FINAL.md). The first three research directions below have working experiments. Dynamic batch execution is supported for selected native kernels. LLVM and CUDA remain optional research directions.

## Later extensions, after the core is verified

Do not let these delay the first five milestones. Preserve this roadmap for later sessions.

1. **CardioEdge workload.** Add Conv1d, inference-time batch normalization folding, pooling and residual connections. Compile a small ECG-style CNN on synthetic input first. Later compare a trained model on patient-separated PTB-XL splits. Separate compiler numerical fidelity from model quality. Research benchmark only, with no clinical claims.
2. **Apple Metal.** Emit a real Metal compute kernel for fused matrix multiply, bias and ReLU. Check device capabilities and verify on the actual Mac. Include dispatch and synchronization overhead. Track both end-to-end and device timings.
3. **Optimization research.** Compare Bayesian search with learned ranking at fixed budgets. Test transfer across Apple Silicon and a Linux CPU using actual measurements. Study mixed precision as a separate accuracy-constrained experiment.
4. **Advanced compiler work.** Consider direct LLVM IR emission, dynamic dimensions or CUDA only after the core study is reproducible. Choose based on measured bottlenecks.
