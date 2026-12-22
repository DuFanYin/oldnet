	return switches.checkpoint_copies && (role_ || q != shard_) && id < (int)layout.stores.size() && layout.stores[(size_t)id].count(q) > 0;
	if (!l.run || !l.run->req || l.terms.checkpoint_every <= 0)
	if (const int32_t c = t.watermark - (t.watermark - first) % l.terms.checkpoint_every; c > t.completed && checkpoint_step(l.run->steps, l.terms.checkpoint_every, c))
	if (!switches.checkpoint_copies || id >= (int)layout.stores.size())
