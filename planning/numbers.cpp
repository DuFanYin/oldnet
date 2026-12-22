	// A node may take the coordinator's role once it has listened a timeout through, by what the nodes before it in the
	// order said last; each says whether it can be spared by what it heard of its own shard's nodes, asked once a poll
	// period from its first on. With fewer than two periods in the timeout it goes by answers given before that, each of
	// which says "not to be spared", and several take the role at once
	else if (2 * T + c.tick_s > F + 1e-9)
		n.fails.push_back({ "poll_ms", std::format("a poll period of {:.0f} ms leaves fewer than two of them in the timeout a node listens through before it may take "
							  "the coordinator's role ({:.0f} ms at most): several take it at once",
							  T * 1e3, (F - c.tick_s) / 2 * 1e3) });
