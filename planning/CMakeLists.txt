# The planning: of a model's data, a layout, the device's and the network's profiles and the settings wanted, the layers'
# division, the steps in flight and kept that fit, and a node's memory item by item. A real node's and a simulation's.
add_library(planning STATIC model_data.cpp stage.cpp sockets.cpp numbers.cpp budget.cpp)
target_link_libraries(planning PUBLIC protocol)
