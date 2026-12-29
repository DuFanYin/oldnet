# formulas/: the system's mathematical model. Most of it is Python, run from the repository's root (formulas/__init__.py).
# Its one program in C++ is survival-odds: the odds that the requests can still be completed when nodes are killed at once.
add_executable(survival-odds survival_odds.cpp)
target_link_libraries(survival-odds PRIVATE protocol)
# (not yet of its constructors' parameters, which are named as the fields)
target_compile_options(survival-odds PRIVATE ${PART_WARNINGS} -Wno-shadow -Wshadow=local)
# The exact odds are checked against every kill set of small layouts and against draws on large ones. The same check must
# fail for odds that forget that a layout makes its blocks as even as it can.
add_test(NAME survival-odds-check COMMAND survival-odds --check)
add_test(NAME survival-odds-broken COMMAND survival-odds --broken)
set_tests_properties(survival-odds-broken PROPERTIES WILL_FAIL TRUE)
