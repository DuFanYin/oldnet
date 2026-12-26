	return failed + s_ns(rates.timeout_s + 2 * rates.told_s);
// h's storage has what p pulls
	return h != p.node && sim.running(h) && nd.store.shards.count(p.shard);
		if (rates.storage > 0) {	// (beside a load, three ranges are read for others, and each has its turn)
			const bool loads = nd.compute.loading && nd.store.shards.count(nd.compute.shard);
			free = std::min(free, rates.storage * dt * (loads ? 3.0 / 4 : 1));
			if (loads)
				at[h].lent_s += free / rates.storage;
		}
		free /= (double)asked;
		// (each asks it for two ranges at once: while the last pieces of one are asked for again the other leaves)
		const double leaves = free > 0 ? dt * rates.range_bytes / free : 0;	// a range's time
		gives_each[h] = free > 0 ? dt * rates.range_bytes / std::max(leaves, (leaves + rates.range_again_s) / 2) : 0;
		a.lent_s = 0;
		carry();
		add(Part::loaded, n, q, 0, (now - a.since) / 1e9, rates.load_s > 0 ? rates.load_s + a.lent_s : 0);
