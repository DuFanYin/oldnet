# model/: the model on one node (a node's share, one step); it knows nothing of networks. One library in three layers,
# each on those before it (tests/layers.py): here the model, step/ a step's mathematics, run/ the running of a step.
# costs/, on run/, is what a layout's layers cost a node, in bytes: the planning's data of the model
# (planning/model_data.h).
add_library(model STATIC gguf_model.cpp tables.cpp tensor_table.cpp hparams.cpp shard.cpp tensor_part.cpp placing.cpp
            direct_read.cpp ggml_log.cpp weights.cpp model.cpp kv_cache.cpp step/stage_plan.cpp
            step/inputs.cpp step/unfused_kernels.cpp step/graph.cpp step/subgraph.cpp run/compute_device.cpp run/row_reader.cpp
            run/graph_cache.cpp run/runner.cpp costs/graph_sizes.cpp costs/layer_costs.cpp costs/splits.cpp)
target_compile_options(model PRIVATE ${PART_WARNINGS})
# Not yet kv_cache.cpp, nor costs/, which includes headers of the planning and the protocol.
set_source_files_properties(kv_cache.cpp costs/graph_sizes.cpp costs/layer_costs.cpp costs/splits.cpp
                            PROPERTIES COMPILE_OPTIONS "${NO_PART_WARNINGS}")
# the ops whose products are rounded before they are added, as llama.cpp's are (step/unfused_kernels.h)
set_source_files_properties(step/unfused_kernels.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_link_libraries(model PUBLIC ggml ggml-base ggml-cpu)
