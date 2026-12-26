// h's storage has what p pulls
	return h != p.node && sim.running(h) && nd.store.shards.count(p.shard);
		if (rates.storage > 0) {	// (beside a load, two ranges are read for others, and each has its turn)
			const bool loads = nd.compute.loading && nd.store.shards.count(nd.compute.shard);
			free = std::min(free, rates.storage * dt * (loads ? 2.0 / 3 : 1));
			if (loads)
				at[h].lent_s += free / rates.storage;
		}
		free /= (double)asked;
		a.lent_s = 0;
		carry();
		add(Part::loaded, n, q, 0, (now - a.since) / 1e9, rates.load_s > 0 ? rates.load_s + a.lent_s : 0);
