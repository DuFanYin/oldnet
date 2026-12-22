	// ... and one of which fewer than two are over in the timeout a node listens through (a tick of 25 ms: 1.9875 s)
	other.poll_s = 1.99;
	CHECK(out(numbers(c, other).fails, "poll_ms"));
	other.poll_s = 1.98;
	CHECK(out(numbers(c, other).costs, "poll_ms") && numbers(c, other).fails.empty());
