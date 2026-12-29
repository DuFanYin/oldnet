"""Tests of tests/units.py on a small protocol/ made here. It passes as the table has it, and a change that breaks a
check gives exactly the findings predicted. Skipped without clang++."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests import units

TREE = {
    "protocol/base/names.h": """#pragma once
namespace protocol {
struct Name {
	int step = 0;
};
struct Optimizations {
	bool parity = true;
};
}
""",
    "protocol/serving/log.h": """#pragma once
#include "protocol/base/names.h"
namespace protocol {
class Log {
public:
	void put(const Name &n) { last = n.step; }
	void drop() { last = 0; }
	int reach() const { return last; }
	int last = 0;
};
}
""",
    "protocol/serving/run.h": """#pragma once
#include "protocol/serving/log.h"
namespace protocol {
class Run {
public:
	Run(Log &log, const Optimizations &switches) : log(log), switches(switches) {}
	void step(const Name &n);
	int at = 0;
private:
	Log &log;
	const Optimizations &switches;
};
}
""",
    "protocol/serving/run.cpp": """#include "protocol/serving/run.h"
namespace protocol {
void Run::step(const Name &n)
{
	at = n.step;
	log.put(n);
}
}
""",
    "protocol/exchange/wants.h": """#pragma once
#include "protocol/serving/run.h"
namespace protocol {
int wants(const Log &log);
}
""",
    "protocol/exchange/wants.cpp": """#include "protocol/exchange/wants.h"
namespace protocol {
int wants(const Log &log)
{
	return log.reach() + 1;
}
}
""",
    "protocol/node.h": """#pragma once
#include "protocol/exchange/wants.h"
namespace protocol {
class Node {
public:
	Node() : parity(switches.parity), run(log, switches) {}
	void leave();
private:
	Optimizations switches;
	bool parity;
	Log log;
	Run run;
};
}
""",
    "protocol/node.cpp": """#include "protocol/node.h"
namespace protocol {
void Node::leave()
{
	if (wants(log) > 0)
		log.drop();
}
}
""",
    "tests/units.tsv": """# a small protocol
unit	base/names	value	-	names	-	-
unit	serving/log	state	-	state:log	-	-
unit	serving/run	state	-	state:kv-cache	serving/log	serving/log
unit	exchange/wants	rule	-	wait:3	serving/log(reach)	-
unit	node	part	-	inputs:1	*	*
only	decision:drop-log	call:Log::drop	Node::leave
wiring	Node::Node
optimize	on
""",
}
# a bundle of references: every field is const or a reference, and one is to another unit's state
HOST = "struct Host {\n\tconst int id;\n\tLog &log;\n};\n"


@unittest.skipUnless(shutil.which("clang++"), "no clang++ here")
class UnitsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for path, text in TREE.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text(text)

    def tearDown(self):
        self.tmp.cleanup()

    def change(self, path, old, new):
        text = (self.root / path).read_text() if (self.root / path).exists() else ""
        if old:
            self.assertEqual(text.count(old), 1, f"{path}: {old!r} is there once")
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(text.replace(old, new) if old else text + new)

    def check(self, prune=False):
        rc, say, u = units.check(self.root, jobs=1, prune=prune)
        new = sorted(set(u.found) - set(u.t.owed)) if u else None
        return rc, new, "\n".join(say)

    def breaks(self, path, old, new, *keys):
        """This change makes the check fail with these findings and no others. Without it the check passes."""
        before = (self.root / path).read_bytes() if (self.root / path).exists() else None
        self.change(path, old, new)
        rc, found, said = self.check()
        self.assertEqual((rc, found), (1, sorted(keys)), said)
        self.assertEqual(said.count("NEW, check "), len(keys), said)
        self.assertIn("The code does something the table forbids, and it is not owed. Change the code.", said)
        if before is None:
            (self.root / path).unlink()
        else:
            (self.root / path).write_bytes(before)
            self.assertEqual((self.root / path).read_bytes(), TREE[path].encode())
        self.assertEqual(self.check()[:2], (0, []))

    def test_as_the_table_has_it(self):
        rc, found, said = self.check()
        self.assertEqual((rc, found), (0, []), said)
        self.assertIn("units: 5 units, 5 classes, 8 functions; owed 0:", said)

    def test_1_a_class_no_units(self):
        self.breaks(
            "protocol/serving/stray.h",
            "",
            "namespace protocol {\nstruct Stray {\n\tint x;\n};\n}\n",
            (1, "Stray", "-", "-", "-"),
        )

    def test_1_a_free_function_no_units(self):
        self.breaks(
            "protocol/serving/stray.cpp",
            "",
            "namespace protocol {\nint stray()\n{\n\treturn 1;\n}\n}\n",
            (1, "serving/stray:stray", "-", "-", "-"),
        )

    def test_2_a_field_written_from_outside_through_a_member(self):
        self.breaks(
            "protocol/serving/run.cpp",
            "\tlog.put(n);\n",
            "\tlog.put(n);\n\tlog.last = 7;\n",
            (2, "serving/run", "step", "serving/log", "last"),
        )

    def test_2_a_bundle_of_references_hides_nothing(self):
        # The write goes through a reference that the parameter holds. Check 4 finds the bundle, and that its reference
        # to a log the unit only reads is not const.
        self.breaks(
            "protocol/exchange/wants.cpp",
            "}\n}\n",
            "}\nstruct Bag {\n\tLog &log;\n};\nvoid through(Bag &bag)\n{\n\tbag.log.last = 1;\n}\n}\n",
            (2, "exchange/wants", "through", "serving/log", "last"),
            (4, "Bag", "-", "-", "bundle"),
            (4, "exchange/wants", "Bag::log", "serving/log", "not-const"),
        )

    def test_2_a_write_in_a_lambda_is_its_writers(self):
        self.breaks(
            "protocol/serving/run.cpp",
            "\tlog.put(n);\n",
            "\tlog.put(n);\n\tauto later = [&] { log.last = 7; };\n\tlater();\n",
            (2, "serving/run", "step", "serving/log", "last"),
        )

    def test_3_a_unit_not_in_its_reads(self):
        self.breaks(
            "protocol/exchange/wants.cpp",
            "int wants(const Log &log)\n{\n",
            "static int of(const Run &run)\n{\n\treturn run.at;\n}\nint wants(const Log &log)\n{\n",
            (3, "exchange/wants", "of", "serving/run", "at"),
        )

    def test_3_a_member_of_another_folder_not_listed(self):
        self.breaks(
            "protocol/exchange/wants.cpp",
            "log.reach() + 1",
            "log.reach() + log.last",
            (3, "exchange/wants", "wants", "serving/log", "last"),
        )

    def test_3_a_method_that_writes_where_it_only_reads(self):
        self.breaks(
            "protocol/exchange/wants.cpp",
            "}\n}\n",
            "}\nvoid mark(Log &log)\n{\n\tlog.put(Name{});\n}\n}\n",
            (3, "exchange/wants", "mark", "serving/log", "put"),
        )

    def test_3_a_member_listed_and_touched_no_more(self):
        self.change("tests/units.tsv", "serving/log(reach)", "serving/log(reach,last)")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (1, []), said)
        self.assertIn("unit exchange/wants lists last of serving/log in its reads and touches it no more", said)

    def test_4_a_bundle_of_references(self):
        self.breaks("protocol/serving/run.h", "class Run {", HOST + "class Run {", (4, "Host", "-", "-", "bundle"))

    def test_4_a_reference_to_a_unit_only_read_is_const(self):
        self.change("tests/units.tsv", "state:kv-cache\tserving/log\tserving/log", "state:kv-cache\tserving/log\t-")
        rc, found, said = self.check()
        self.assertEqual(
            (rc, found),
            (
                1,
                [
                    (3, "serving/run", "step", "serving/log", "put"),
                    (4, "serving/run", "Run::log", "serving/log", "not-const"),
                ],
            ),
            said,
        )

    def test_4_a_reference_to_a_unit_after_it(self):
        self.breaks(
            "protocol/serving/log.h",
            "\tint last = 0;\n",
            "\tint last = 0;\n\tconst class Run *run = nullptr;\n",
            (4, "serving/log", "Log::run", "serving/run", "not-before"),
            (4, "serving/log", "Log::run", "serving/run", "not-listed"),
        )

    def test_5_what_nothing_takes_back_in_another_place(self):
        self.breaks(
            "protocol/serving/run.cpp",
            "\tlog.put(n);\n",
            "\tlog.put(n);\n\tlog.drop();\n",
            (5, "decision:drop-log", "Run::step", "call:Log::drop", "-"),
        )

    def test_6_a_switch_read_past_the_wiring(self):
        self.breaks(
            "protocol/serving/run.cpp",
            "\tat = n.step;\n",
            "\tat = switches.parity ? n.step : 0;\n",
            (6, "switch", "Run::step", "parity", "-"),
        )

    def test_6_the_core_includes_an_optimization(self):
        self.change("protocol/optimize/parity.h", "", "#pragma once\nnamespace protocol {\n}\n")
        self.assertEqual(self.check()[:2], (0, []))
        self.breaks(
            "protocol/serving/run.cpp",
            '#include "protocol/serving/run.h"\n',
            '#include "protocol/serving/run.h"\n#include "protocol/optimize/parity.h"\n',
            (6, "include", "protocol/serving/run.cpp", "-", "-"),
        )

    def test_6_off_it_only_counts(self):
        self.change("tests/units.tsv", "optimize\ton", "optimize\toff")
        self.change("protocol/serving/run.cpp", "\tat = n.step;\n", "\tat = switches.parity ? n.step : 0;\n")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (0, []), said)
        self.assertIn("6: off, 1 it would find", said)

    def test_owed_passes_and_must_go_once_it_holds_no_more(self):
        line = "owed\t2\tserving/run\tstep\tserving/log\tlast\n"
        self.change("tests/units.tsv", "", line)
        rc, found, said = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("NO MORE: units.tsv:10: owed no more: 2 serving/run step serving/log last", said)
        self.assertIn("`python3 tests/units.py --prune` takes every such thing out", said)
        self.change("protocol/serving/run.cpp", "\tlog.put(n);\n", "\tlog.put(n);\n\tlog.last = 7;\n")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (0, []), said)
        self.assertIn("owed 1: 0 classes leaving, check 1: 0, 2: 1,", said)
        (self.root / "protocol/serving/run.cpp").write_text(TREE["protocol/serving/run.cpp"])
        rc, found, said = self.check(prune=True)
        self.assertEqual(rc, 0, said)
        self.assertEqual((self.root / "tests/units.tsv").read_text(), TREE["tests/units.tsv"])

    def test_a_leaving_class_may_not_grow_and_its_line_goes_with_it(self):
        self.change("protocol/serving/run.h", "class Run {", HOST + "class Run {")
        self.change("tests/units.tsv", "", "leaving\tHost\t2\tthe run is made with its log\n")
        self.assertEqual(self.check()[:2], (0, []))
        self.change("protocol/serving/run.h", "\tLog &log;\n};", "\tLog &log;\n\tint more;\n};")
        rc, found, said = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("Host, leaving, has 3 members no unit claims, not 2: it may not grow", said)
        (self.root / "protocol/serving/run.h").write_text(TREE["protocol/serving/run.h"])
        rc, found, said = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("NO MORE: units.tsv:10: Host is listed as leaving and is gone", said)

    def test_a_member_claimed_is_its_claimers(self):
        # The table gives Run::at to serving/log, so Run::step writes another unit's field.
        self.change("tests/units.tsv", "unit\tserving/log\tstate\t-\t", "unit\tserving/log\tstate\tRun::at\t")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (1, [(2, "serving/run", "step", "serving/log", "at")]), said)
        self.change("tests/units.tsv", "state\tRun::at\t", "state\tRun::gone\t")
        rc, found, said = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("NO MORE: units.tsv:3: unit serving/log claims Run::gone, which is not there", said)

    def test_prune_takes_out_all_that_holds_no_more_and_adds_nothing(self):
        # an owed line that is not so, a claim of what is not there, a member listed and not touched, a leaving class
        # that is gone, and one with fewer members than its line says
        self.change("protocol/serving/run.h", "class Run {", HOST + "class Run {")
        self.change("tests/units.tsv", "state\t-\tstate:log", "state\tRun::gone\tstate:log")
        self.change("tests/units.tsv", "serving/log(reach)", "serving/log(reach,last)")
        self.change(
            "tests/units.tsv",
            "",
            "owed\t2\tserving/run\tstep\tserving/log\tlast\n"
            "leaving\tOutside\t4\tgone\nleaving\tHost\t3\tthe run is made with its log\n",
        )
        rc, found, said = self.check()
        self.assertEqual((rc, found, said.count("NO MORE: ")), (1, [], 5), said)
        rc, found, said = self.check(prune=True)
        self.assertEqual((rc, found), (0, []), said)
        self.assertIn("pruned: 5 things that hold no more taken out of units.tsv, nothing added", said)
        self.assertEqual(
            (self.root / "tests/units.tsv").read_text(),
            TREE["tests/units.tsv"] + "leaving\tHost\t2\tthe run is made with its log\n",
        )
        # What the code does against the table is not added to it.
        self.change("protocol/serving/run.cpp", "\tlog.put(n);\n", "\tlog.put(n);\n\tlog.last = 7;\n")
        before = (self.root / "tests/units.tsv").read_text()
        rc, found, said = self.check(prune=True)
        self.assertEqual((rc, found), (1, [(2, "serving/run", "step", "serving/log", "last")]), said)
        self.assertEqual((self.root / "tests/units.tsv").read_text(), before)

    def test_a_method_called_on_a_value_of_its_own_writes_no_one(self):
        # The rule puts into a log that it made itself: it uses the log's unit, and writes nothing of it.
        self.change(
            "protocol/exchange/wants.cpp",
            "}\n}\n",
            "}\nint tried()\n{\n\tLog mine;\n\tmine.put(Name{});\n\treturn mine.reach();\n}\n}\n",
        )
        self.change("tests/units.tsv", "serving/log(reach)", "serving/log(reach,put)")
        self.assertEqual(self.check()[:2], (0, []))

    def test_summary_counts_the_table_and_holds_it_against_a_revision(self):
        def git(*args):
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                cwd=self.root,
                check=True,
                capture_output=True,
            )

        self.change(
            "tests/units.tsv",
            "",
            "owed\t2\tserving/run\tstep\tserving/log\tlast\n"
            "owed\t3\texchange/wants\twants\tserving/log\tlast\nleaving\tHost\t2\tthe run's own\n",
        )
        counts = "units: owed 3: 1 classes leaving, check 1: 0, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0"
        self.assertEqual(units.summary(self.root), [counts + "; no table at HEAD to hold it against"])
        git("init", "-q")
        git("add", "tests/units.tsv")
        git("commit", "-q", "-m", "the table")
        self.change("tests/units.tsv", "owed\t2\tserving/run\tstep\tserving/log\tlast\n", "")
        self.change("tests/units.tsv", "leaving\tHost\t2\tthe run's own\n", "")
        self.change("tests/units.tsv", "", "owed\t3\texchange/wants\tof\tserving/run\tat\n")
        counts = "units: owed 2: 0 classes leaving, check 1: 0, 2: 0, 3: 2, 4: 0, 5: 0, 6: 0"
        self.assertEqual(
            units.summary(self.root),
            [
                counts + "; against HEAD (3): 2 taken out, 1 added",
                "    added: owed\t3\texchange/wants\tof\tserving/run\tat",
            ],
        )

    def test_a_class_template_is_seen_through_its_instantiations(self):
        # What a template writes through its argument's type is known only where it is instantiated. It counts for the
        # template's member.
        keeper = (
            "template <class Of> class Keeper {\npublic:\n\texplicit Keeper(Of &of) : of(of) {}\n"
            "\tvoid keep()\n\t{\n\t\tof.last = 7;\n\t}\nprivate:\n\tOf &of;\n};\n"
        )
        self.change("protocol/serving/run.h", "class Run {", keeper + "class Run {")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (0, []), said)
        self.assertIn("units: 5 units, 6 classes, 10 functions; owed 0:", said)
        self.change("protocol/serving/run.cpp", "\tlog.put(n);\n", "\tlog.put(n);\n\tKeeper<Log>(log).keep();\n")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (1, [(2, "serving/run", "keep", "serving/log", "last")]), said)
        self.assertIn("Keeper::keep writes Log::last, a field of serving/log", said)

    def test_what_a_templates_arguments_bring_from_above_is_not_the_templates(self):
        # OnChange<Log> compares two logs. If that counted for the template, base/names would touch serving/log.
        self.change(
            "protocol/base/names.h",
            "struct Optimizations {",
            "template <class Key> class OnChange {\npublic:\n\tbool is(const Key &key) const\n\t{\n"
            "\t\treturn last == key;\n\t}\nprivate:\n\tKey last;\n};\nstruct Optimizations {",
        )
        self.change(
            "protocol/serving/log.h",
            "\tint last = 0;\n",
            "\tint last = 0;\n\tbool operator==(const Log &) const = default;\n",
        )
        self.change("protocol/serving/run.cpp", "\tlog.put(n);\n", "\tlog.put(n);\n\tOnChange<Log>().is(log);\n")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (0, []), said)
        self.assertIn("1 touches of a unit above by a template's instantiation", said)

    def test_what_it_does_not_see_is_counted(self):
        self.change(
            "protocol/serving/run.h",
            "class Run {",
            "template <class Gone> void each(Log &log, Gone gone)\n{\n\tgone(log);\n\tgone.done(log);\n}\nclass Run {",
        )
        rc, found, said = self.check()
        self.assertEqual((rc, found), (0, []), said)
        self.assertIn("not seen: 2 calls of a target not known, in 1 functions' templates and generic lambdas", said)
        # Once the template is instantiated, its call of the lambda is seen, and the lambda writes the log's field.
        self.change(
            "protocol/serving/run.cpp", "\tlog.put(n);\n", "\tlog.put(n);\n\teach(log, [](Log &l) { l.last = 7; });\n"
        )
        self.change("protocol/serving/run.h", "\tgone.done(log);\n", "")
        rc, found, said = self.check()
        self.assertEqual((rc, found), (1, [(2, "serving/run", "step", "serving/log", "last")]), said)
        self.assertIn(
            "not seen: 0 calls of a target not known, in 0 functions' templates and generic lambdas never "
            "instantiated in protocol/ (1 more in 1 with ones instantiated",
            said,
        )


if __name__ == "__main__":
    unittest.main()
