	size_t checkpoint_most() const { return kv_cache_most(set.n_ctx); }	// a KV cache of every position (Settings::n_ctx)
