# Titan 1.0 for Apple M5

In Terminal, from the extracted Titan directory, run:

    ./demo.command

Expected output ends in PASS. The sample is a trained residual CNN. The five 8 × 8 inputs are normalized float32 handwritten digits. The classifier predicts 3 2 5 7 1. Learn the command-line options with ./titan --help.

    ./titan digits.titan --inspect
    ./titan digits.titan digits.f32 --classify
    ./titan digits.titan digits.f32 > logits.f32
    ./titan wave.titan wave.f32 > waveform-output.f32
    shasum -a 256 -c SHA256SUMS

Both inputs are contiguous little-endian float32. The waveform fixture contains eight synthetic 12 × 1000 signals and produces five floats per example. Its model uses random parameters and tests numerical execution only. It is not a diagnostic tool.

For repeated use run ./titan digits.titan --serve and send a little-endian 32-bit byte count and raw tensor for each request on stdin. Read the same framing from stdout. Close stdin to exit. Keep model files immutable. Use separate output paths.

No Python, compiler, network or package installation is needed. Tested locally on arm64 Apple M5 with macOS 27.2.1. This is a local ad-hoc signed build, not a notarized installer. The native model files are for trusted use. SHA256SUMS checks local integrity. The paired HTML report covers the v4 kernel study. selection.json describes this release's recalibrated digit model.
