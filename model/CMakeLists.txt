# model/: the model on one node (a node's share, one step); it knows nothing of networks. One library in four layers,
# each on those before it (tests/layers.py): here the model and what a node holds of it, graph/ a step's mathematics,
# run/ the running of a step, cost/ what it costs.
add_library(model STATIC gguf_model.cpp weights.cpp hparams.cpp model_shard.cpp model.cpp stage_plan.cpp cost/budget.cpp
            tables.cpp graph/inputs.cpp graph/graph.cpp graph/subgraph.cpp run/graph_cache.cpp run/runner.cpp
            run/row_reader.cpp run/pad.cpp cost/graph_sizes.cpp)
target_link_libraries(model PUBLIC ggml ggml-base ggml-cpu)
