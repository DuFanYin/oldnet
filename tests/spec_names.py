                                 spec/2-decisions/integrated/Integrated.tla and nothing else, each symbol it gives is defined in
                                 the file it gives, and spec/conformance/actions.md's table of the actions is the one
                                 the table makes; with --logs, also that the protocol writes each transition log
                                 action it gives
        errors.append("spec/conformance/actions.md: no table of the spec's actions (between its two lines: DOC_FROM, DOC_TO)")
        errors.append("spec/conformance/actions.md: its table of the spec's actions is not code.tsv's (spec_names.py --table)")
