# The planning: of a model's data, a layout, the device's and the network's profiles and the settings wanted, the layers'
# division, the steps in flight and kept that fit, and a node's memory item by item. A real node's and a simulation's.
add_library(planning STATIC model_data.cpp stage.cpp sockets.cpp numbers.cpp budget.cpp)
target_link_libraries(planning PUBLIC protocol)
# plan: a layout's plan printed, of a model's data (main.cpp)
add_executable(plan main.cpp)
target_link_libraries(plan PRIVATE planning)
# model-info: what a model holds, and what a node of a layout holds of it (model_info.cpp). It reads the model and gives a
# real node's budget, so it links the library node. Nothing else of the planning knows a model (tests/layers.py).
add_executable(model-info model_info.cpp)
target_link_libraries(model-info PRIVATE node)
