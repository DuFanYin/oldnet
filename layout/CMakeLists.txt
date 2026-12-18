# layout/: how the model is cut across the nodes, and what each node holds. Its files are at the levels of the parts
# they serve (tests/layers.py), so each joins the library of its level: the layout's geometry the protocol's; what a
# node holds of the model and what a layout's layers cost the model's; a node's budget, which reads the runtime's
# buffers, the node's.
target_sources(protocol PRIVATE layout.cpp)
target_sources(protocol-tests PRIVATE layout_test.cpp)
target_sources(model PRIVATE model_shard.cpp layer_costs.cpp graph_sizes.cpp)
target_sources(node PRIVATE node_budget.cpp)

# model-info: what the model holds, and a node's memory by the budget (analysis/layouts.py reads its --costs and
# --layouts)
add_executable(model-info model_info.cpp)
target_link_libraries(model-info PRIVATE node)
