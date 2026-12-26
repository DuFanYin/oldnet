// a shard lost (the scenarios' cluster: shard 4's two nodes killed): a node moved, the
// checkpoints, the tokens, and no recomputation; every one an event, as many as were counted
	CHECK(parse(o, { "--fault", "kill:4,13@10" }));
	CHECK(r.done && r.moves == 1 && r.recomputations == 0 && r.checkpoints_completed > 0);
