COUNTS = ("   {t:.3f} node {n}: counts protocol admissions={a} moves={m} take_overs={o} datagrams_in=5\n")
    0: "   0.008 node 0: ready on shard 0\n" + COUNTS.format(t=10, n=0, a=0, m=0, o=0) +
       COUNTS.format(t=31, n=0, a=0, m=0, o=0),
    1: "   0.005 node 1: ready on shard 1\n" +
       COUNTS.format(t=5, n=1, a=0, m=3, o=0) +
       "   12.500 node 1: ready on shard 1\n" + COUNTS.format(t=31, n=1, a=0, m=0, o=0),
       "shard 1\nrepack: a line of llama.cpp's\n" + COUNTS.format(t=31, n=2, a=0, m=1, o=0),
       COUNTS.format(t=31, n=4, a=1, m=0, o=1),
            "coordinator", "request", "admitted", "token", "off", "off", "on", "ready", "assigned", "ready",
            "token", "done", "end"])
        lost = [e for e in self.events if e["e"] != "assigned"]
        self.assertIn(("moves", 0, 1), from_run.differences(self.d, self.run_, lost))
        self.assertEqual(protocol_lines.kind_of("node 3: log 0_1 (64 bytes, 00ab00cd00ef0012) written"),
                         "node N: log N_N (N bytes, N) written")
