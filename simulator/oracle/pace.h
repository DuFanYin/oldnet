//   and its storage's reads, shared among those that pull of it and with the load of its own shard, and at the end of
//   each range what was lost on the way asked again; its own link down and its storage's writes at most;
// - loaded: its storage has them; its compute side does. To take: their read, and what it reads meanwhile for those that
//   pull of it;
	// - pulled, 4.1, with 5% lost; a node that asks on of one that cannot give, 4.7 to 5.1;
	// - pulled, 1.9;
	// - caught-up, 1.9; stepped, 1.6; walked, 1.6, on a storage of 0.2 MB/s, whose time is not in what a step takes;
	// - the cores', 0.11 and 0.36: weights given at the link up's full rate take 0.11 of the compute node's core, and
		double lent_s = 0;	// as it loads: its storage's time for those that pull of it
