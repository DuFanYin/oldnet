# model/: the model on one node (a node's share, one step); it knows nothing of networks. One library in three layers,
# each on those before it (tests/layers.py): here the model, step/ a step's mathematics, run/ the running of a step.
# costs/, on run/, is what a layout's layers cost a node, and how long they take it on the device's network
# (device/network.h).
add_library(model STATIC gguf_model.cpp weights.cpp hparams.cpp shard.cpp model.cpp kv_cache.cpp step/stage_plan.cpp tables.cpp
            step/inputs.cpp step/graph.cpp step/subgraph.cpp run/host_costs.cpp run/pad.cpp run/graph_cache.cpp run/runner.cpp
            run/row_reader.cpp costs/graph_sizes.cpp costs/layer_costs.cpp costs/splits.cpp)
target_link_libraries(model PUBLIC ggml ggml-base ggml-cpu)
