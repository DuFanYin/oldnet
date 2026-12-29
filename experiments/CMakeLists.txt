# experiments/: besides its Python, its programs. Against llama.cpp (llama/): model-check, the model against
# llama.cpp's reference outputs, which llama/model_check.py runs, and dump-ref, which makes them; model-check --gen
# cuts a request into steps as the protocol does. A run (run/): calibrate, the tables of the host's costs a device's
# time is charged by, made once for a run. bench/: pad-bench, one shard's steps with the device's time charged.
add_executable(model-check llama/model_check/main.cpp llama/model_check/compare.cpp llama/model_check/generate.cpp
               llama/model_check/hashes.cpp llama/model_check/local_nodes.cpp llama/model_check/reference.cpp)
target_link_libraries(model-check PRIVATE model protocol)
add_executable(dump-ref llama/dump_ref.cpp)
target_link_libraries(dump-ref PRIVATE llama ggml ggml-base ggml-cpu)

add_executable(calibrate run/calibrate.cpp)
target_link_libraries(calibrate PRIVATE emulated)
add_executable(pad-bench bench/pad_bench.cpp)
target_link_libraries(pad-bench PRIVATE emulated)

# PART_WARNINGS: not yet the files that include headers of the protocol, the planning or the runtime.
set_source_files_properties(llama/dump_ref.cpp llama/model_check/reference.cpp
                            PROPERTIES COMPILE_OPTIONS "${PART_WARNINGS}")
