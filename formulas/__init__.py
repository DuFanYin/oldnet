"""The system's mathematical model as code: a module a section of the model's write-up, each runnable, printing the
numbers the write-up cites, a line each: "key value  # what it is". From the repository's root, in the container, the
build made (build/):

  python3 -m formulas.<section>          survival, token_time, memory, link, absence, log, replay,
                                         shard_lost, recovery, resumed, traffic, ideal_time, chosen, churn, token_only,
                                         snapshot, snapshot_cost, stored_shards, rotation, example; other_spec, the same
                                         sections of another model, on other devices (facts.using)

Each fact comes from where it is kept (facts.py): the layout's profile and the model's data (simulator/profiles/),
the device's and the network's spec (device-info --device), the plan (plan, of planning/), the survival odds
(survival-odds); what a program computes is taken of it, and where a section reckons the same number by its formula
it asserts the two agree. A number is reckoned in one place, and every other section takes it of there. A number
measured, not reckoned, is a named constant of the section it belongs to (a token's time: token_time). cited.tsv
is what the write-up cites of each; tests/cited_numbers.py holds every module to it.
"""
