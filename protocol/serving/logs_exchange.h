// What the process gives others of the requests' logs in its storage: the logs as the owner of their values (Owner).
// A value its log holds, written or being written, is given of the storage to whoever asks it of the node while no lane
// holds it in memory (Node::asked_of), whatever stage the log is of and whether a lane runs its request or not: read
// once at a time (Logs::read), a few at once whoever asks, and held while there is something of it to give (Reads). A
// slice of a part or of a sum the log holds whole is held as the whole is: asked for, the whole is read and the slice cut
// of it (Graph::cut), so that what a record says its log holds is given by whichever name it is asked. A value that
// could not be read is given to no one; what becomes of a storage that cannot read what its log holds is the node's to
// say (Node::input). It asks for nothing: what a log lacks is for a lane to take.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/reads.h"
#include "protocol/exchange/values.h"
#include "protocol/io/storage.h"
#include "protocol/serving/log.h"

namespace protocol {

struct LogsExchange final : Owner {
	LogsExchange(Logs &logs, const Graph &graph, const Terms &terms, const Timing &times, NodeStorage &store)
		: Owner(Give::Most{ Give::stored_most(terms, times), 0 }), logs(logs), graph(graph), terms(terms), times(times), store(store), reads(terms.range_bytes)
	{
	}
	Logs &logs;
	const Graph &graph;
	const Terms &terms;
	const Timing &times;
	NodeStorage &store;
	Reads reads;		// the values it reads of its storage for others, each whole

	Reading reading() const override { return Reading{ -1, &no_told }; }
	uint64_t held_bytes() const override { return reads.bytes(); }
	bool holds(const Name &n) const override { return reads.held(unsliced(n)); }
	// (a slice: cut of the whole, which stays as long as pieces of the slice wait: what is held for others is so many
	// wholes and what is cut of them)
	Values::Bytes to_give(const Name &n, Class of) const override;
	void gave(const Name &n, Class of, uint64_t now) override { reads.gave(unsliced(n), of, now); }
	// a log holds it, or the whole it is a slice of: read when asked for
	bool stores(const Name &n) const override { return logs.holder(unsliced(n)) != nullptr; }
	bool will_have(const Name &n) const override { return stores(n); }
	bool read_for(const Name &n, Class of, uint64_t now) override
	{
		reads.ask(unsliced(n), of, now);
		return true;
	}
	Give::WillHave will_have_by() const override
	{
		Give::WillHave w{};
		w.stored = logs.losses();
		return w;
	}
	void read(uint64_t now);	// what was given goes, and what is asked of it is read of its storage in its turn
	void read_done(const Name &n, bool ok, std::vector<char> &&data, uint64_t now)	// ... and one is read, or was not
	{
		if (ok)
			reads.came(n, std::make_shared<const std::vector<char>>(std::move(data)), now);
		else
			reads.failed(n);
	}
	// What it holds read for others at most (Reads): of what a step waits for, and of what a log is filled with. (A slice
	// cut of one is held by its pieces that wait for the link up alone: Uplink::outbox_most)
	static uint64_t read_most(const Terms &t) { return 2 * Reads::two * (t.range_bytes + value_held); }

	bool asks() const override { return false; }
	void say_wants(const Sources &, const std::vector<Peers::Changed> &, const std::vector<int32_t> &) override {}
	bool takes(const Name &) const override { return false; }
	void put(const Name &, std::vector<char> &&) override {}
};

}	// namespace protocol
