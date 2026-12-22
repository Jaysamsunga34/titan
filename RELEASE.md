Current integrated release instructions are in [FINAL.md](FINAL.md). The original CPU package is documented below.

See [the research extension](EXTENDED.md) for the latest Metal, Linux and PTB-XL work. Earlier status entries below describe the CPU release.
 
# Titan 1.0 · Apple M5 CPU

Use release/Titan/demo.command to run the trained classifier. No build step is required for the native package. The binary supports all four model formats. Model format numbers describe the file layout. The 1.0 release number applies to the integrated CPU distribution.

## Developer entry points

Run make release to check dependencies, run the regression suite and sanitizers, verify the standalone executable and wheel, replay the optimizer comparison, then create and test release/Titan-M5.zip. Use Python 3.11, uv, Apple Clang, Make and the dependencies pinned in Makefile. Extract the newly built zip to a fresh directory for distribution. The Python wheel is a separate dense-only deployment path.

* Read docs/LEARN_TITAN.md for FX capture, IR and lowering. See titan.py, ir.py, backend.py and tuning.py.
* For CNNs use standalone/export_cnn.py and standalone/v4/README.md. For accuracy-constrained selection use standalone/select_model.py with independent calibration and validation tensors. It filters file size and relative RMS limits before timing. Among models within 3% of the lowest median time, it chooses the lowest validation error. Results are written atomically on success.
* Run the digit study from standalone with ../.venv/bin/python release_study.py and scikit-learn installed, or supply its digits.csv.gz path. The original 128 calibration examples were split into 64 for calibration and 64 for selection. The existing 360 test examples were scored after selection. This is a repeat evaluation, not a new test population. The selected static model uses 1.1 times the observed calibration range. The 0.9 variant failed the 2% relative RMS limit. FP32 exceeded the 100,000-byte cap. Selection timings are in release/selection.json.
* Run standalone/cardioedge.py for a synthetic 12-channel compiler parity exercise. release/wave.json records the result. No patient data, disease labels or clinical validation are involved.
* The historical eight-network benchmark is in standalone/v4/report.html. It used the original v4 calibrated models, not the recalibrated release classifier. Static INT8 was faster than FP32 on seven of eight cases. The pointwise grid case was slower.
* extras/search.py replays Gaussian-process lower-confidence-bound selection on saved historical timings. The first choice is the heuristic. Each additional choice sees only earlier trial labels. The independent recheck set scores the winner. At four trials median regret was 63.5% for GP, 0% ridge, 89.9% random and 291.3% heuristic. These are candidate-count replays, not fresh wall-clock results. See release/search.json.
* extras/metal.mm is an experimental standalone probe. It compiled but returned no Metal device in the build session. No Metal results are claimed. Linux CPU replication, CUDA, a direct LLVM backend and a patient-separated PTB-XL experiment are outside this local M5 CPU release. See docs/ROADMAP.md for longer-term research.

The package includes source, compiled local artifacts and research records. Models and runtime files must be trusted. The M5 build is ad-hoc signed for local use and not notarized or published.
