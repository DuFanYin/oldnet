// What the process gives others of the requests' logs and headers in its storage: these as the owner of their values
// (Owner). A value a log or a header holds, written or being written, is given of the storage to whoever asks it of the
// node while no lane holds it in memory (Node::asked_of), whatever stage the log is of and whether a lane runs its
// request or not: read
// once at a time (Logs::read), a few at once whoever asks, and held while there is something of it to give (Reads). A
// slice of a part or of a sum the log holds whole is held as the whole is: asked for, the whole is read and the slice cut
// of it (Graph::cut), so that what a record says its log holds is given by whichever name it is asked. A value that
// could not be read is given to no one; what becomes of a storage that cannot read what its log holds is the node's to
// say (Node::input). What a log lacks is for a lane to take. What a header lacks, the request itself or tokens, is asked for
// here, of a node that says it has it (say_wants): no step waits for it. A token a step waits for the lane asks for,
// where it is made
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/reads.h"
#include "protocol/exchange/values.h"
#include "protocol/io/storage.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/log.h"

namespace protocol {

struct LogsExchange final : Owner {
	LogsExchange(Logs &logs, Headers &headers, const Graph &graph, const Terms &terms, const Timing &times, NodeStorage &store)
		: Owner(Give::Most{ Give::stored_most(terms, times), 0 }), logs(logs), headers(headers), graph(graph), terms(terms), times(times), store(store),
		  reads(terms.range_bytes)
	{
	}
	Logs &logs;
	Headers &headers;
	const Graph &graph;
	const Terms &terms;
	const Timing &times;
	NodeStorage &store;
	Reads reads;		// the values it reads of its storage for others, each whole

	Reading reading() const override { return {}; }
	uint64_t held_bytes() const override { return reads.bytes(); }
	bool holds(const Name &n) const override { return reads.held(unsliced(n)); }
	// (a slice: cut of the whole, which stays as long as pieces of the slice wait: what is held for others is so many
	// wholes and what is cut of them)
	Values::Bytes to_give(const Name &n, Class of) const override;
	void gave(const Name &n, Class of, uint64_t now) override { reads.gave(unsliced(n), of, now); }
	// a log holds it, or the whole it is a slice of, or a header: read when asked for
	bool stores(const Name &n) const override { return logs.holder(unsliced(n)) != nullptr || headers.holds(n); }
	bool will_have(const Name &n) const override { return stores(n); }
	bool read_for(const Name &n, Class of, uint64_t now) override
	{
		reads.ask(unsliced(n), of, now);
		return true;
	}
	Give::WillHave will_have_by() const override
	{
		Give::WillHave w{};
		w.stored = logs.losses() + headers.losses();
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
	static uint64_t read_most(const Terms &t) { return 2 * Reads::three * (t.range_bytes + value_held); }

	// What the headers lack: the request itself, then its tokens, one after another from the first, of the node heard last
	// that says it has them, while it answers; so many at once, as one datagram asks for; but what the lane's run asks for
	// (lane; none: there is none). heard: what endpoint x says of a request, a node or
	// the request's requester. Each time it speaks: whoever was heard last may be gone, and another says what it said
	// before
	static constexpr int names_at_once = 32;
	const Fetch *lane = nullptr;
	void heard(int32_t x, const RequestSaid &s)
	{
		if (headers.lacks(s))
			more[s.request.requester] = More{ x, s };
	}
	void say_wants(const Sources &, const std::vector<int32_t> &) override;
	bool takes(const Name &n) const override { return (n.kind == Kind::token || n.kind == Kind::request) && !headers.holds(n); }
	void put(const Name &n, std::vector<char> &&bytes) override { headers.put(n, std::move(bytes)); }

private:
	struct More {
		int32_t x = -1;		// who says so
		RequestSaid said;
	};
	std::map<int32_t, More> more;	// by requester: who has what its header lacks
};

}	// namespace protocol
