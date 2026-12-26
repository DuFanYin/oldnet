	Paced(const SimulateOptions &o, double faster = 1)
		: sim(build(o, 1)), oracle(*sim, recovery_of(o, sim->env.layout, sim->env.set), rates(o, faster))
	Rates rates(const SimulateOptions &o, double faster) const
		r.up *= faster;
		r.down *= faster;
		r.storage *= faster;
// the three left that hold them (12, 14, and 21, which leads): 32.7 MB at 7.5 MB/s. Each part is timed once; with links and storages
// said to be ten times as fast, the pull is the one slow
	// (the timeout, and twice what 22 nodes take to be told: 3.94 meetings of 0.25 s and a trip one after another)
	CHECK(found.size() == 1 && std::abs(found[0].due_s - (4 + 2 * 3.942 * 0.274)) < 0.01 && found[0].times() < 1, p.str());
	CHECK(it != loaded.end() && it->took_s > 35 && it->times() > 0.7 && it->times() < 1.2, p.str());
