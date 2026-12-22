# Titan standalone · Apple M5

The inference executable needs only arm64 macOS on Apple M5. Tested on macOS 27.2.1. It links libSystem only. The supplied binary is locally signed, not notarized. No Python, PyTorch, compiler or network is used for inference.

From the unpacked folder run

    ./titan model.titan input.f32 > prediction.f32
    cmp prediction.f32 expected.f32

A silent cmp indicates exact agreement with the included Titan fixture. This example is a 32 × 128 input, a 208-unit hidden layer, ReLU, a 128-unit output and a residual connection. Both input and output are headerless row-major little-endian float32 files. Each row here takes 512 bytes. Set the output to a separate path. Use --bench after the input path for 40 warmups and 200 call durations in nanoseconds on stderr. Only the first prediction is written to stdout.

## Export your own model

This one-time conversion happens in the full Titan source checkout, using the existing PyTorch environment. Export only trusted models. From the Titan root in Python:

    import torch
    from torch import nn
    from standalone.export_model import export
    model = nn.Sequential(nn.Linear(64,128), nn.ReLU(), nn.Linear(128,64)).eval()
    x = torch.randn(32,64)
    export(model,x,"example.titan")
    x.numpy().tofile("example.f32")

    # From the shell
    standalone/titan example.titan example.f32 > example-output.f32

Only the executable, exported weights and new input are needed on the inference machine. Input must have the trained feature count. Batch is inferred from file length and can change without re-export. Export uses the existing matching rules, including example batch and layer output widths of at least 32. Dense export supports biased Linear, two biased Linear layers with an intermediate ReLU and an optional terminal input residual. Re-export after changing weights.

## Storage and bounds

Legacy TITAN001 followed by six little-endian uint32 words encodes kind (0 linear, 1 MLP, 2 residual), input width, first layer output width, final width, and two reserved zeros. Each layer stores transposed weights padded to a multiple of 32 columns, then unpadded bias. The loader checks dimensions and exact file lengths. Use trusted immutable files. No checksum or authentication is embedded. Dimension limit 16,384, file limit 1 GiB and combined output and scratch limit 512 MiB. Raw input cannot detect an incorrect width if the file length is still divisible by the expected row length.

## Development

In the full project, make -C standalone rebuilds with Apple Clang. kernel.cpp is the archived Titan SME kernel linked into the executable. Run .venv/bin/python standalone/verify.py to check the example and malformed inputs. Reproduce the study using .venv/bin/python standalone/benchmark.py and .venv/bin/python standalone/report.py. These overwrite the example and measurements. The eager process loads matching PyTorch state dicts, while Titan loads offline packed weights. See report.html for timing boundaries and limitations. The original compiler and wheel remain available for other workflows.

## Version 2 · convolution and quantization

The old dense model still works. For a new Conv1d example from this directory:

    ./titan v2/w8.titan v2/input.f32 > result.f32
    cmp result.f32 v2/w8.f32

The example uses a batch of five, 21 channels, 227 time steps, 56 filters, kernel 5, stride 2, padding 2 and ReLU. Output is 5 × 56 × 114. Replace w8 with fp in both commands for the FP32 model.

Use the same offline export function with a single nn.Conv1d or nn.Conv2d, optionally followed by nn.ReLU in nn.Sequential. Call export(model.eval(), x, "net.titan", quantize=True) for W8. Layout is NCL or NCHW. Numeric zero padding, stride and optional bias are supported. Groups, dilation beyond 1, stacked convolutions and mixed conv/dense graphs are unsupported. Spatial sizes are fixed by the example, batch can vary. Inputs must be contiguous CPU float32. No native PyTorch dependency.

W8 uses symmetric signed values −127 through 127 with a separate maximum-absolute-value scale per output channel. Bias stays float32. The engine expands weights once at load for SME, so disk savings do not imply reduced resident memory or integer arithmetic speedups.

## Persistent protocol

    ./titan v2/fp.titan --serve

Use a subprocess with binary stdin/stdout. For each request, write a little-endian uint32 byte count followed by the raw float32 tensor and flush. Read a uint32 response byte count and that many bytes. Send one request at a time. EOF shuts down cleanly. Invalid frames terminate the process. Frames are limited to 256 MiB. The process retains the mapped model, expanded weights and buffers sized for the largest request so far. --profile inserts an extra uint64 compute duration in nanoseconds after the response length. --bench remains available for single files.

TITAN002 uses an 8-byte magic and 16 little-endian uint32 fields: kind (3 for convolution), flattened input width, hidden or filter width, output channels, W8 flag, ReLU flag, input channels, height, width, kernel height/width, stride height/width, padding height/width, reserved zero. Conv1d uses height 1. FP32 layers use the legacy padded layout. W8 layers store scales, the padded transposed int8 matrix and biases. Inputs and weights must be trusted and immutable.

Run python test_stream.py to check both storage modes and varying batches. Reproduce the new study with python study.py and python summarize_v2.py from this directory using the project environment. Outputs replace v2/ measurements and fixtures. The v2 report covers random synthetic models, not trained-task accuracy.

## Version 3 · multi-layer CNNs

See v3/README.md for the true W8A8 and FP32 graph exporter, native sample commands and limits. v3/report.html summarizes the six fresh networks. The v2 quantize=True option remains weight-only. Use export_cnn(..., int8=True) for integer convolution.

## Version 4 · static quantization

See v4/README.md and v4/report.html for calibrated INT8, packed intermediate activations, residual blocks, classification heads, trained digits fixtures and benchmarks.
