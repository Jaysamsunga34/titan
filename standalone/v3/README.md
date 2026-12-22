# Titan v3 · standalone CNNs on Apple M5

From the unpacked release directory run the following. The executable uses macOS libSystem and no Python runtime. It is locally signed and tested on Apple M5 macOS 27.2.1.

    ./titan v3/int8.titan v3/input.f32 > prediction.f32
    cmp prediction.f32 v3/int8.f32
    ./titan v3/fp.titan v3/input.f32 > float.f32
    cmp float.f32 v3/fp.f32

The sample input is 3 × 9 × 347, the output 3 × 37 × 86. Both are contiguous float32. Silent cmp means the output matches its native fixture. The same executable runs earlier TITAN001 and TITAN002 models. For persistent inference, substitute --serve for the input path. The protocol in the parent README is unchanged.

## Offline export from the complete source tree

    import torch
    from torch import nn
    from standalone.export_cnn import export_cnn
    net = nn.Sequential(
        nn.Conv2d(3,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2), nn.Conv2d(32,48,3,padding=1),
        nn.BatchNorm2d(48), nn.ReLU(), nn.AvgPool2d(2),
        nn.Conv2d(48,10,1)).eval()
    x = torch.randn(2,3,32,32)
    export_cnn(net,x,'cnn.titan',int8=True)
    x.numpy().tofile('cnn.f32')

Run standalone/titan cnn.titan cnn.f32 > output.f32. Export uses the supplied shape. No calibration dataset is required. Set int8=False for the faster measured FP32 path. Use trusted immutable files and finite input values. Input shape is NCL or NCHW, with variable batch and fixed spatial dimensions.

Supported models are flat eval Sequential stacks up to 64 stages. Convolutions use groups 1, unit dilation, numeric zero padding, optional bias, optional immediately following matching eval BatchNorm with running statistics, then optional ReLU. Batch normalization is folded before quantization. MaxPool and AvgPool use floor mode without padding, unit dilation and normal averaging. No skip connections, grouped convolution, adaptive pooling or dense head in v3. The earlier dense/weight-only exporter is unchanged.

The 32-byte header starts with TITAN003, followed by little-endian uint32 stage count, INT8 flag, channels, height, width and reserved zero. Per-stage headers contain ten uint32 values: operation (0 convolution, 1 max, 2 average), output channels, kernel height and width, strides, padding, ReLU and reserved zero. FP32 weights retain the v2 layout. INT8 uses one scale per output channel, signed bytes in groups of four reduction lanes with channels padded to 32 and reduction padded to four, then FP32 biases. The 16,384 reduction cap bounds signed dot products within INT32. Input patches use one dynamic symmetric scale per sample per convolution. Both operands use symmetric rounding to signed bytes. SMOPA accumulates in INT32 before conversion to FP32 for rescaling, bias, activation and pooling. Two reusable intermediate buffers alternate between stages.

## Reproduction

From standalone in the Titan development environment run make, python verify_cnn.py, python verify.py, python test_stream.py, python cnn_study.py and python report_cnn.py. The last two replace the archived results and fixtures. Inspect the binary using otool -tvV titan | grep smopa. The study uses PyTorch eager FP32 as the reference. Its random models and random running statistics do not estimate application-level accuracy. The report includes compute and pipe latency. INT8 includes the expense of dynamic quantization and repacking. This study did not isolate those costs individually.
