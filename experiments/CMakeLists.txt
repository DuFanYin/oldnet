# experiments/: besides its Python, two programs. model-check: the model against llama.cpp's reference outputs, which
# model_check.py runs, and dump-ref, which makes them; model-check --gen cuts a request into steps as the protocol does
add_executable(model-check model_check/main.cpp model_check/check.cpp)
target_link_libraries(model-check PRIVATE model protocol)
add_executable(dump-ref dump_ref.cpp)
target_link_libraries(dump-ref PRIVATE llama ggml ggml-base ggml-cpu)
