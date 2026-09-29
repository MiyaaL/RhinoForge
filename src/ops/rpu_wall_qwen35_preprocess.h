#pragma once
#include <ATen/ATen.h>
// Known-failing diagnostic only: exact process environment opt-in is required.
// Availability is false by default, even when the two source programs exist.
bool rpu_wall_qwen35_preprocess_available();
void rpu_wall_qwen35_preprocess(at::TensorList raw, at::TensorList intermediate,
    at::TensorList horizontal, at::TensorList vertical, const at::Tensor& lut,
    const at::Tensor& output, at::IntArrayRef geometry);
