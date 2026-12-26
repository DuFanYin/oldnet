		t.said("node 21: request 22/1 into lane 0 (epoch 2)");
		R"({"t":12.346,"e":"admitted","by":21,"request":"22/1","lane":0})",
// a shard lost (the scenarios' cluster: shard 4's two nodes killed): a node moved, the
// tokens; every one an event, as many as were counted
	CHECK(parse(o, { "--fault", "kill:4,13@10" }));
	CHECK(r.done && r.moves == 1);
	CHECK(count(lines, "assigned") == r.moves && count(lines, "coordinator") == r.take_overs && count(lines, "admitted") == r.admissions);
	// every node of a shard loads it at the start, and the one moved loads another
	CHECK(count(lines, "ready") >= 18 + r.moves && count(lines, "wrong") == 0);
