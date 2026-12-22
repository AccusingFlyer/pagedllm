INT4 quality on the CPU, to choose the format before spending GPU time.

PyTorch ran the model in FP32 with each weight matrix replaced by its quantized and expanded version. "Scale and base" rows used the C++ code in `src/quantize.cpp`. The "scale only" row used a PyTorch copy of the first version of that code.

These are not GPU engine results. The sample is small (12,264 tokens), so treat them as a comparison between formats. "INT4-all" also quantizes the embedding and output layer.
