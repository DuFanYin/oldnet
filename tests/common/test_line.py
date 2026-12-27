"""common.line: the lines of a process's output that programs read, read and written (common/line.h has the
form). What the C++ writes, as its own test has it (tests/common/line_test.cpp), is read back here.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import re
import tempfile
import unittest
from pathlib import Path

from common import ROOT, line


class Read(unittest.TestCase):
    def test_an_event(self):
        x = line.read("    12.346 node 3: ready shard=5")
        self.assertEqual(x, (12.346, "node 3", "ready", {"shard": 5}))
        self.assertEqual((x.number, x.is_counts), (3, False))
        x = line.read("     0.000 run: off node=3")
        self.assertEqual((x.speaker, x.number, x.kind, x.values), ("run", None, "off", {"node": 3}))

    def test_counts(self):
        x = line.read("   227.991 node 0: counts net in_udp=9578 in_bytes=46398024 lost=0")
        self.assertEqual((x.kind, x.is_counts), ("counts net", True))
        self.assertEqual(list(x.values.items()), [("in_udp", 9578), ("in_bytes", 46398024), ("lost", 0)])

    def test_each_type_of_value_as_the_cpp_writes_it(self):
        """the lines of tests/common/line_test.cpp, after a time and whose they are"""
        def values(said):
            return line.read("     1.000 node 0: " + said).values

        self.assertEqual(values("assigned shard=3 was=-1"), {"shard": 3, "was": -1})
        self.assertEqual(values("loaded shard=5 s=2.125"), {"shard": 5, "s": 2.125})
        self.assertEqual(values("n most=18446744073709551615 least=-9223372036854775808"),
                         {"most": 18446744073709551615, "least": -9223372036854775808})
        self.assertEqual(values("storage shards=[3,7]"), {"shards": [3, 7]})
        self.assertEqual(values("cut a=[0,1,2] b=[]"), {"a": [0, 1, 2], "b": []})
        self.assertEqual(values('wrong text="step 3: 2 = [1,1] ok"'), {"text": "step 3: 2 = [1,1] ok"})
        self.assertEqual(values(r'run command="--set a=\"b c\" \\d" n=1'), {"command": r'--set a="b c" \d', "n": 1})
        self.assertEqual(values(r'wrong text="two\nlines"'), {"text": "two\nlines"})
        self.assertEqual(values('wrong text=""'), {"text": ""})

    def test_a_sentence_is_no_line(self):
        for said in ("    20.100 node 3: request (5,1) still for 2.0 s: node 3: shard 4, step 7",
                     "     1.000 node 3: memory at its most: resident 61.20 MiB (shared 2.00): values held 1.00",
                     "     1.000 node 3: budget of stage 0 (layers 0-1): weights 100.00",
                     "     1.000 node 3: asked to end (Terminated)",
                     "     1.000 node 3: ready shard=5 and more",            # something after the values
                     "     1.000 node 3: ready shard=x",                     # no value
                     "     1.000 node 3: Ready shard=5",
                     "     1.000 node 3: ready",                             # nothing carried
                     "  the requesters start at 2.000 s in the logs",
                     "llama_model_loader: loaded meta data with 23 key-value pairs", ""):
            self.assertIsNone(line.read(said), said)

    def test_the_version_is_the_cpps(self):
        """VERSION against the events_version of common/line.h"""
        header = (ROOT / "common" / "line.h").read_text()
        self.assertEqual(re.findall(r"\bevents_version = (\d+);", header), [str(line.VERSION)])

    def test_all_of_a_text(self):
        text = ("     1.000 node 0: start incarnation=1 logs=0 values=0\nsomething else\n"
                "     2.000 node 0: ready shard=0\n")
        self.assertEqual([x.kind for x in line.read_all(text)], ["start", "ready"])


class Write(unittest.TestCase):
    def test_what_is_written_reads_back(self):
        """every type of value, a text with blanks, an equals sign, quotes, brackets, a backslash and a line's end"""
        values = {"node": 3, "wiped": True, "s": 2.125, "a": (0, 1, 2), "b": [],
                  "text": 'cut 1 = [2,3] "said" \\ and\nmore'}
        said = line.write(12.3456, "run", "cut", **values)
        self.assertEqual(said, '    12.346 run: cut node=3 wiped=1 s=2.125 a=[0,1,2] b=[] '
                               'text="cut 1 = [2,3] \\"said\\" \\\\ and\\nmore"')
        x = line.read(said)
        self.assertEqual((x.time, x.speaker, x.kind), (12.346, "run", "cut"))
        self.assertEqual(x.values, values | {"wiped": 1, "a": [0, 1, 2]})

    def test_a_value_of_any_name(self):
        said = line.write(1, "run", "cut", time=2, speaker=3, kind=4)
        self.assertEqual(line.read(said).values, {"time": 2, "speaker": 3, "kind": 4})

    def test_as_the_cpp_writes_it(self):
        self.assertEqual(line.write(0, "run", "off", node=3), "     0.000 run: off node=3")
        self.assertEqual(line.write(12.3456, "node 3", "ready", shard=5), "    12.346 node 3: ready shard=5")


class Find(unittest.TestCase):
    def test_a_line_of_a_kind_with_a_value(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "node0.log"
            log.write_text('     1.000 node 0: loaded shard=0 first=0 last=1 bytes=7 rows="remote" s=2.100\n')
            self.assertEqual(line.main(["loaded", "rows=remote", str(log)]), 0)
            self.assertEqual(line.main(["loaded", str(log)]), 0)
            self.assertEqual(line.main(["loaded", "rows=here", str(log)]), 1)
            self.assertEqual(line.main(["ready", str(log)]), 1)


if __name__ == "__main__":
    unittest.main()
