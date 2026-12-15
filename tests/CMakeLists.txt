# tests/: ctest's tests, the unit tests and the simulation's scenarios (a few minutes)

add_executable(protocol-tests protocol/main.cpp protocol/layout_msg.cpp protocol/directory.cpp protocol/client.cpp
               protocol/node.cpp protocol/checkpoints.cpp protocol/relay.cpp protocol/pieces.cpp)
target_link_libraries(protocol-tests PRIVATE protocol)
add_test(NAME protocol-tests COMMAND protocol-tests)

add_test(NAME simulation-suite COMMAND simulate --suite)
add_test(NAME simulation-net COMMAND simulate --check-net)
add_test(NAME simulation-judge COMMAND simulate --check-judge)
# a checkpoint off its shard: node 3 fetched shard 2, made X(2, 0) there and restarted on its home shard 0 with it
# in its storage; the push to shard 2's storer is cut, so node 3 is its only holder. Once shard 2's nodes are gone,
# the client tells the node it puts there that node 3 holds it, and that node goes on from it with no
# recomputation (any_holder: one would be found not needed by the judge, which takes from any holder too)
set(ANY_HOLDER --stages 3 --P 1 --replicas 2 --spares 3 --store 2 --prompt 7 --n-gen 1000
    --set checkpoint_every=1000 --set steps_kept=2000 --fault kill:5@0.5 --fault kill:8@0.5 --fault kill:4@0.5
    --fault restart:2@0.5-60 --fault restart:7@0.5-90 --fault "cut:1|3@33.005-60" --fault restart:3@120-121
    --fault kill:0@140 --fault kill:6@140 --fault kill:2@150)
add_test(NAME simulation-any-holder COMMAND simulate ${ANY_HOLDER})
# the same with any_holder off, a checkpoint pulled from and counted on the nodes on its shard and its storers only
# (Layout::gives_checkpoint): the new node finds X(2, 0) at a dead end, then the empty state (the prompt's values
# are no longer kept), and the client recomputes from the start, which the judge must find needed
add_test(NAME simulation-any-holder-off COMMAND simulate ${ANY_HOLDER} --set any_holder=0)

# model-tests: the model's parts that need no model file (which graphs a Runner keeps, the rows a step reads)
add_executable(model-tests model_tests.cpp)
target_link_libraries(model-tests PRIVATE model)
add_test(NAME model-tests COMMAND model-tests)

add_executable(runtime-tests runtime_tests.cpp)
target_link_libraries(runtime-tests PRIVATE node)
add_test(NAME runtime-tests COMMAND runtime-tests)
