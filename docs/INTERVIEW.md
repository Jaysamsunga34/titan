# Ten questions about Titan

1. **Where does PyTorch stop?** FX captures the graph and PyTorch owns tensor storage. Clang compiles Titan's loops. Program invokes them through ctypes.
2. **Why transpose Linear?** PyTorch stores each output feature as a row. Multiplication needs the corresponding column of W transposed.
3. **When is fusion unsafe?** If another edge reads the signed matrix product, replacing it with a rectified value changes that consumer. ir.optimize checks the use count.
4. **Why do live ranges include the last use?** The consuming kernel may write its result before finishing its reads. ir.plan keeps both slots live through that step.
5. **Where can numerical drift enter?** Different reduction orders and multiply-add contraction change rounding. The backend disables contraction and tests absolute and relative tolerances.
6. **What invalidates code?** Source, graph, schedule, backend revision, platform, flags and compiler identity determine the key. Each Program binds its own frozen constants.
7. **Why might packing lose?** Transposition costs time and extra space. Short runs can end before the improved locality pays for preparation.
8. **How is leakage controlled?** Entire shape groups stay together and feature statistics come only from training. The independent sweep cannot change a choice.
9. **When is compilation amortized?** With 10 ms setup and 2 µs savings per call, 5,000 calls tie and 5,001 save time. A slowdown never pays back.
10. **Why time two interfaces?** Program.bind retains ready buffers. Program.__call__ also validates and allocates. Their difference helps locate overhead for small models.
