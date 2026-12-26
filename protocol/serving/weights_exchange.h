// What the process takes of others and gives them of the shards' weights and the stages' tables: its storage as the
// owner of them (Owner). It pulls the ranges its storage is to hold and lacks (Residence), and reads the ranges it
// holds for those that ask, a few at once. No lane's section says of them: a node says what its storage holds of
// itself alone.
#pragma once
#include <cstdint>
#include <optional>

#include "protocol/base/graph.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/reads.h"
#include "protocol/exchange/sources.h"
#include "protocol/exchange/values.h"
#include "protocol/io/storage.h"
#include "protocol/serving/residence.h"

namespace protocol {

struct WeightsExchange final : Owner {
	WeightsExchange(Residence &res, const Graph &graph, const Terms &terms, const Timing &times, NodeStorage &store)
		: Owner(Give::Most{ Give::stored_most(terms, times), 0 }), res(res), graph(graph), terms(terms), times(times), store(store), reads(terms.range_bytes)
	{
	}
	Residence &res;
	const Graph &graph;
	const Terms &terms;
	const Timing &times;
	NodeStorage &store;
	Reads reads;	// the ranges it reads of its storage for others: those of its shard's weights for who is on that shard, and those that are only one more copy

	Reading reading() const override { return Reading{ -1, &no_told }; }
	uint64_t held_bytes() const override { return in.held_bytes() + reads.bytes(); }
	bool holds(const Name &n) const override { return res.holds(n); }	// (its storage)
	Values::Bytes to_give(const Name &n, Class of) const override { return reads.held(n, of); }
	void gave(const Name &n, Class of, uint64_t now) override { reads.gave(n, of, now); }
	bool stores(const Name &n) const override { return res.holds(n); }	// a range its storage holds: read when asked for
	bool will_have(const Name &n) const override { return res.holds(n); }
	bool read_for(const Name &n, Class of, uint64_t now) override
	{
		reads.ask(n, of, now);
		return true;
	}
	Give::WillHave will_have_by() const override
	{
		Give::WillHave w{};
		w.stored = res.stored_changes;
		return w;
	}
	void read(uint64_t now);	// what was given goes, and the ranges asked of it are read of its storage in their turn
	void read_done(const Name &range, bool ok, std::vector<char> &&data, uint64_t now)	// ... and one is read, or was not
	{
		if (ok)
			reads.came(range, std::make_shared<const std::vector<char>>(std::move(data)), now);
		else
			reads.failed(range);
	}
	// what it holds read for others at most, as a node's budget counts it (Node::held_most): of a shard's first copy, and of
	// one more
	static uint64_t read_most(const Terms &t) { return 2 * Reads::three * (t.range_bytes + value_held); }
	// a shard's weights, or a stage's tables, pulled into its storage: of as many nodes at once as answer and say their
	// storage holds them, and as its link down takes (Link::givers_at_once), of each two ranges (Residence::of_each, Sources::
	// pick). All is one more copy but the first of
	// its own shard's weights (first: Peers::Mates::first_copy): with a shard's nodes wiped together and one node left that
	// holds its weights, the first has them in the time of one, and they are two then to give the rest. What is only one
	// more copy begins no new range while something more pressing is on its way to the node (pressed: a log's values): who
	// gives it cannot put the one before the other on this node's link down
	bool first = true, pressed = false;
	bool one_more_copy() const { return res.pulled && !(first && res.pulls_its_shard()); }
	void say_wants(const Sources &src, const std::vector<Peers::Changed> &heard) override;
	bool takes(const Name &n) const override { return !n.request; }
	void put(const Name &n, std::vector<char> &&bytes) override { res.put(n, std::move(bytes), store); }
};

}	// namespace protocol
