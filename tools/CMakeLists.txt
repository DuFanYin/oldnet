# tools/: programs on top of the parts, not part of the system

# model-info: what the model holds, and a node's memory by the budget (src/analysis/layouts.py reads its --costs and
# --layouts)
add_executable(model-info model_info.cpp)
target_link_libraries(model-info PRIVATE node)

# model-check: the model against llama.cpp's reference outputs, and dump-ref, which makes them; model-check
# --gen cuts a request into steps as the protocol does
add_executable(model-check model_check/main.cpp model_check/check.cpp)
target_link_libraries(model-check PRIVATE model protocol)
add_executable(dump-ref dump_ref.cpp)
target_link_libraries(dump-ref PRIVATE llama ggml ggml-base ggml-cpu)

# pad-bench: one shard's steps with the device's time charged (model/run/pad.h)
add_executable(pad-bench pad_bench.cpp)
target_link_libraries(pad-bench PRIVATE node)
