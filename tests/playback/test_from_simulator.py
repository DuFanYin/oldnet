     7.091 simulation: after-admit: node 4, shard -1, needs shard -1
simulation-result: ok=1 seed=1 nodes=5 shards=2 requests=1 done=1 t_end=39.000 admissions=1 \
take_overs=1 moves=1 alive=4
            "request", "coordinator", "admitted", "off", "off", "assigned", "on", "ready", "token",
            "token", "done", "end"])
        self.assertEqual(self.events[9], {"t": 14.157, "e": "assigned", "node": 2, "shard": 1, "was": 0})
        self.assertEqual(self.events[10], {"t": 16.0, "e": "on", "node": 3, "wiped": True})
        self.assertEqual(len(rows), 6)
