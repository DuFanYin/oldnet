// leave its shard without a node) before the others. The turn is the poll period's, by the clock: whom it tells follows
// from what it heard and from the time, never from how often it told, so that an answer that changes nothing it heard
// brings no telling anew
	const uint32_t period = (uint32_t)((now - started_) / times.poll);
		if (const int32_t x = (int32_t)((period * (uint32_t)most + (uint32_t)k) % (uint32_t)layout.N); ev.absent(x, now))
