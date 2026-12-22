# Titan v4 · calibrated inference

Run from the release root on Apple M5, arm64 macOS 27. The executable is locally signed, has not been notarized and links only libSystem. No Python runtime is needed for inference.

    ./titan v4/static.titan v4/input.f32 > output.f32
    cmp output.f32 v4/static.f32
    ./titan v4/digits-static.titan v4/digits.f32 > logits.f32
    od -An -t f4 logits.f32

The first sample is a 2 × 11 × 401 input with 2 × 37 × 100 output. The digit sample contains five 1 × 8 × 8 images normalized by 16. Read the 50 output floats as five rows of ten logits. Argmax labels are 3, 2, 5, 7, 1. Replace static with dynamic or fp to select another kernel. The persistent --serve and --profile protocols are unchanged. Use only trusted model and data files.

## Export from the full source checkout

Run from the standalone directory with the project environment:

    import torch
    from cases4 import classifier
    from export_cnn import export_cnn
    net = classifier().eval()
    net.load_state_dict(torch.load("v4/digits.pt", weights_only=True))
    images = torch.from_file("v4/digits.f32", size=320).reshape(5,1,8,8)
    export_cnn(net,images,"fp.titan")
    export_cnn(net,images,"dynamic.titan",int8=True)
    # For production use a separate representative calibration tensor.
    # export_cnn(net,images,"static.titan",int8=True,calibration=calibration_images)

Calibration uses float32 forward passes through the frozen model with per-layer absolute maxima divided by 127. Calibration inputs must reflect deployment data, have the same non-batch dimensions and remain separate from evaluation. Re-export for new weights or changed distributions. Scale choice affects clipping and precision.

## Runtime and scope

TITAN004 adds residual flags and static scales to the previous sequential format. Pass int8=True with calibration to select it. The initial scale occupies the last header word, and a float scale precedes each stage header. Quantization mode 2 denotes static. Residual flags 1 and 2 mark the start and end of an identity block. Filters are reordered into channel groups of four then kernel positions. Activation storage groups four neighboring signed bytes per spatial position, padded to 32 positions. SMOPA accumulates in INT32. Bias, activation scaling and residual rescaling use floating-point registers. Intermediate tensors, saved skips and max/average pool results stay in signed bytes. The last stage emits FP32. Average pool rounds to nearest with ties toward positive infinity. Input is quantized once. Float inputs and outputs remain directly usable by callers.

Existing v3 constraints still apply. Supported additions are the provided two-convolution ResidualBlock, global AdaptiveAvgPool1d/2d to one position, Flatten and a Linear head lowered to pointwise convolution. Static graphs must end in a convolution or classifier. No projections, arbitrary branches or training in the native runtime. Use the provided block unmodified.

## Evidence and reproduction

From standalone with the project's virtual environment run make, python verify4.py, python verify_cnn.py, python verify.py and python test_stream.py. profile_v4.py instruments the old dynamic path on the previous shapes. Run python study4.py, python digits4.py and python report4.py to regenerate the study. These commands overwrite benchmark files. digits4.py accepts a path to scikit-learn's datasets/data/digits.csv.gz or uses an installed sklearn package. The data is the 1,797-sample optical digits dataset distributed with scikit-learn, originally by E. Alpaydin and C. Kaynak. The raw dataset is not bundled.

The training split is a seeded random partition of this local dataset, not the original UCI benchmark split. Results are specific to this model and machine. The trained accuracy test is separate from the synthetic latency comparison. The source archive includes the model state, numerical metrics and raw timings. Startup, compilation and calibration are excluded from warm timing.
