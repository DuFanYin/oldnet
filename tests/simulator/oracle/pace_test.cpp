	Paced(const SimulateOptions &o, double faster = 1)
		: sim(build(o, 1)), oracle(*sim, recovery_of(o, sim->env.layout, sim->env.set), rates(o, faster))
	Rates rates(const SimulateOptions &o, double faster) const
		r.up *= faster;
		r.down *= faster;
		r.storage *= faster;
// Shard 4's nodes gone, and all but one of each other shard's of its stage: a node of another stage comes, and pulls the
// weights of the two left that hold them (12 and 14): 32.7 MB at 5 MB/s. Each part is timed once; with links and storages
// said to be ten times as fast, the pull is the one slow
	const SimulateOptions o = with({ "kill:3-5,13,21@10" });
	CHECK(pulled.size() == 1 && pulled[0].shard == 4 && pulled[0].due_s > 6 && pulled[0].due_s < 7 && found[0].node == pulled[0].node, p.str());
	// (the timeout, and twice what 22 nodes take to be told: 3.94 meetings of 0.25 s and a trip one after another)
	CHECK(found.size() == 1 && std::abs(found[0].due_s - (4 + 2 * 3.942 * 0.274)) < 0.01 && found[0].times() < 1, p.str());
	const Paced back(with({ "kill:3-5,13,21@10", "restart:0@10-12" }));
// A shard's six nodes gone, and one comes: alone, it gives its parts of a step to five times the nodes it does where
	o.faults = { "kill:1,5,9,13,17,21@10" };
	CHECK(it != loaded.end() && it->took_s > 35 && it->times() > 0.7 && it->times() < 1.2, p.str());
