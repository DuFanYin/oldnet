"""The system's mathematical model as code: a module a section of the model's write-up, each runnable, printing the
numbers the write-up cites, a line each: "key value  # what it is". From the repository's root, in the container, the
build made (build/):

  python3 -m formulas.<section>          survival, token_time, after_loss, memory, link, absence, log, replay,
                                         shard_lost, recovery, requests_at_once, ideal_time, chosen, churn,
                                         checkpoint_size
  python3 -m formulas.drafts.<draft>     roster: a draft, checked against no run

Each fact comes from where it is kept (facts.py): the layout's profile and the model's data (simulator/profiles/),
the device's and the network's spec (model-info --device), the plan (plan, of planning/), the survival odds
(survival-odds); what a program computes is taken of it, and where a section reckons the same number by its formula
it asserts the two agree. A number measured, not reckoned, is a named constant of the section it belongs to. cited.tsv
is what the write-up cites of each; tests/cited_numbers.py holds every module to it.
"""
