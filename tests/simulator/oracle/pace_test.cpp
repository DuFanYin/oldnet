	Paced(const SimulateOptions &o, double faster = 1)
		: sim(build(o, 1)), oracle(*sim, recovery_of(o, sim->env.layout, sim->env.set), rates(o, faster))
	Rates rates(const SimulateOptions &o, double faster) const
		r.up *= faster;
		r.down *= faster;
		r.storage *= faster;
// the three left that hold them (12, 14, and 21, which leads): 32.7 MB at 7.5 MB/s. Each part is timed once; with links and storages
// said to be ten times as fast, the pull is the one slow
	CHECK(it != loaded.end() && it->took_s > 35 && it->times() > 0.7 && it->times() < 1.2, p.str());
