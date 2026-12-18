# model/: the model on one node (a node's share, one step); it knows nothing of networks. One library in three layers,
# each on those before it (tests/layers.py): here the model, step/ a step's mathematics, run/ the running of a step.
# Files of layout/ and device/ join it at their levels: what a node holds of the model (layout/model_shard), the
# device's time a step is charged (device/pad), what a layout's layers cost (layout/layer_costs, layout/graph_sizes).
add_library(model STATIC gguf_model.cpp weights.cpp hparams.cpp model.cpp step/stage_plan.cpp tables.cpp step/inputs.cpp
            step/graph.cpp step/subgraph.cpp run/graph_cache.cpp run/runner.cpp run/row_reader.cpp)
target_link_libraries(model PUBLIC ggml ggml-base ggml-cpu)

# model-tests: the model's parts that need no model file (which graphs a Runner keeps, the rows a step reads)
add_executable(model-tests model_tests.cpp)
target_link_libraries(model-tests PRIVATE model)
add_test(NAME model-tests COMMAND model-tests)
