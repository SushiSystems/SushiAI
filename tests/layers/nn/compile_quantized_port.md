# tests/layers/nn/compile_quantized_port.cpp

A compile-only unit. An unfilled `NN::QuantizedPort` names no input value and no adapter, so a
calibration never reads a port no layer wrote.
