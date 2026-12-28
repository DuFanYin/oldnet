// The model's ops on the CPU (ModelOps::hc_combine and ModelOps::ple_conv, model/step/graph.h) whose bits are
// llama.cpp's only if each product is rounded before it is added: llama.cpp computes the product and the sum apart.
// This file alone is compiled with -ffp-contract=off (model/CMakeLists.txt), so the compiler fuses no multiply-add in
// it. An op that must not be fused goes here, and nothing else does.
#pragma once
#include "ggml.h"

namespace model {

// ggml's custom ops (ggml_custom_op_t): thread ith of nth computes its part of dst from dst's sources.
void hc_post_rows(ggml_tensor *dst, int ith, int nth, void *userdata);
void ple_conv_rows(ggml_tensor *dst, int ith, int nth, void *userdata);  // userdata: the dilation

}  // namespace model
