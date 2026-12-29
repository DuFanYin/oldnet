# The planning, of numbers alone: from a model's data, a layout, the devices, the network and the settings wanted, how the
# layers are divided, what a node's memory and storage hold, and whether the numbers chosen hold. A real node and a
# simulation go by it. It knows no model (tests/layers.py).
add_library(planning STATIC model_data.cpp stage.cpp sockets.cpp numbers.cpp step_time.cpp recovery_bound.cpp budget.cpp)
target_link_libraries(planning PUBLIC protocol device)
# plan: a layout's plan printed, of a model's data (main.cpp)
add_executable(plan main.cpp)
target_link_libraries(plan PRIVATE planning)
foreach(target planning plan)
  target_compile_options(${target} PRIVATE ${PART_WARNINGS})
endforeach()
