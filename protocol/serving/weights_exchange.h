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
#include "protocol/exchange/sources.h"
#include "protocol/exchange/values.h"
#include "protocol/io/storage.h"
#include "protocol/serving/residence.h"

namespace protocol {

struct WeightsExchange final : Owner {
	WeightsExchange(Residence &res, const Graph &graph, const Terms &terms, const Timing &times, NodeStorage &store)
		: res(res), graph(graph), terms(terms), times(times), store(store)
	{
	}
	Residence &res;
	const Graph &graph;
	const Terms &terms;
	const Timing &times;
	NodeStorage &store;
	Values read{ true };	// the ranges read of its storage for others, held while they are asked for

	Reading reading() const override { return Reading{ -1, &no_told, terms.request.retention_steps }; }
	uint64_t held_bytes() const override { return in.held_bytes() + read.bytes(); }
	bool holds(const Name &n) const override { return res.holds(n); }	// (its storage)
	Values::Bytes to_give(const Name &n) const override { return read.share(n); }
	// a range read is kept while it is asked for: by one for whom it is only one more copy, only the one read as that
	// (make), so that no such asker keeps another from being read for those on its shard
	void asked(const Name &n, uint64_t now, bool spare) override
	{
		if (!spare || spare_read == n)
			read.asked(n, now);
	}
	bool makes_on_demand(const Name &n) const override { return res.holds(n); }	// a range its storage holds: read
	bool will_have(const Name &n) const override { return res.holds(n); }		// ... until it is read
	Give::WillHave will_have_by() const override
	{
		Give::WillHave w{};
		w.stored = res.stored_changes;
		return w;
	}
	void make(uint64_t now);	// the ranges asked of it, read of its storage
	void read_done(const Name &range, bool ok, std::vector<char> &&data, uint64_t now)	// ... and one is read, or was not
	{
		if (ok)
			out.made(read, range, std::move(data), now);
		else
			out.not_made(read, range, &now);
	}
	// a shard's weights, or a stage's tables, pulled into its storage: as many ranges at once as nodes that answer say
	// their storage holds them, and as its link down takes (Link::givers_at_once)
	const std::vector<Want> &wants(const Sources &src, const std::vector<Peers::Changed> &heard, const std::vector<int32_t> &spoke, bool &same) override;
	bool takes(const Name &n) const override { return !n.request; }
	void put(const Name &n, std::vector<char> &&bytes) override { res.put(n, std::move(bytes), store); }

private:
	std::vector<Want> ranges;	// what it wants, as it last said
	std::optional<Name> spare_read;	// the range read or being read as one more copy (make)
};

}	// namespace protocol
