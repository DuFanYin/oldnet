            "request", "coordinator", "admitted", "off", "off", "checkpoint", "assigned", "on",
        self.assertEqual(self.events[10], {"t": 14.157, "e": "assigned", "node": 2, "shard": 1, "was": 0})
        self.assertEqual(self.events[11], {"t": 16.0, "e": "on", "node": 3, "wiped": True})
