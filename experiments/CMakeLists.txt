# experiments/: besides its Python, its programs. Against llama.cpp (llama/): model-check, the model against
# llama.cpp's reference outputs, which llama/model_check.py runs, and dump-ref, which makes them; model-check --gen
# cuts a request into steps as the protocol does. A run (run/): calibrate, the tables of the host's costs a device's
# time is charged by, made once for a run. Predictions (predict/): survival-odds, the odds of completing when nodes are
# killed at once; model-info, what the model holds and a node's memory by the budget. bench/: pad-bench, one shard's
# steps with the device's time charged.
add_executable(model-check llama/model_check/main.cpp llama/model_check/check.cpp)
target_link_libraries(model-check PRIVATE model protocol)
add_executable(dump-ref llama/dump_ref.cpp)
target_link_libraries(dump-ref PRIVATE llama ggml ggml-base ggml-cpu)

add_executable(survival-odds predict/survival_odds.cpp)
target_link_libraries(survival-odds PRIVATE protocol)
# the exact odds against every kill set of small layouts and draws on large ones; and odds that forget the homes'
# ring closes, which the check must catch
add_test(NAME survival-odds-check COMMAND survival-odds --check)
add_test(NAME survival-odds-broken COMMAND survival-odds --broken)
set_tests_properties(survival-odds-broken PROPERTIES WILL_FAIL TRUE)
add_executable(model-info predict/model_info.cpp)
target_link_libraries(model-info PRIVATE node)
add_executable(calibrate run/calibrate.cpp)
target_link_libraries(calibrate PRIVATE node)
add_executable(pad-bench bench/pad_bench.cpp)
target_link_libraries(pad-bench PRIVATE node)
