// The headers of the requests in a node (spec/2-decisions/queue): of each requester, the latest of its requests the node
// heard of. A requester has one request at a time and numbers them itself, each past every number it heard of and used, so
// its number i says that those before it ended, and one place a requester remembers for good what every one of them ended.
// That its last ended it says by the number after, under which there is no request.
//
// A header is the request itself and the tokens made of it. It is made of what the node hears (the other nodes, the
// requesters, the request itself and tokens that come), by one rule: of a requester's numbers the greater stands, and the
// header and the logs of the one before go. The node decides by its headers as it holds them; it says, and is counted
// for, what is written in its storage (NodeStorage: the request itself and the tokens in the header's log, the rest in the
// request's mark). Of a number whose request itself is not here it says so.
//
// The bytes are the storage's. In memory are those of one request alone, the one the node computes (compute, held); of
// each other, however many queue or are computed, here is no more than its name and how many tokens it has.
//
// The requests that are here themselves, a token of them lacked, queue, in the order of their numbers (ByNumber), the same
// to every node. A node computes the first of them, but one that a node there says it has every token of: of that one it
// lacks the tokens alone, and asks for them.
//
// Of a request whose every token is written here the logs (Logs) go. Nothing here knows of a lane or a run.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/io/storage.h"
#include "protocol/serving/log.h"

namespace protocol {

class Headers {
public:
	using Bytes = std::shared_ptr<const std::vector<char>>;
	Headers(Logs &logs, NodeStorage &store, int n_ctx) : logs_(logs), store_(store), n_ctx_(n_ctx) {}
	Headers(const Headers &) = delete;
	Headers &operator=(const Headers &) = delete;

	using Said = RequestSaid;

	// ---- what it is made of
	// as the process starts, the logs found (Logs::found): what the storage holds; what of it is of no header goes
	void found(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored);
	// of another node, or of a requester its own; next: one past the greatest number it knows of (Datagram::next)
	void hear(int32_t from, std::span<const Said> said, uint32_t next);
	// the request itself, or a token of it, comes (false: not wanted, or no such)
	bool put(const Name &n, std::vector<char> &&bytes);
	bool wrote(const LogId &id, const Name &n);	// the storage answers (whether that was the last token of a request: computed)
	void wrote(const RequestMark &m);

	// ---- what the node decides by: the headers as it holds them
	// The request to compute (none: there is none): the first queued that no node there has every token of. there(x): node
	// x is there
	template <class There> std::optional<RequestId> first(There there) const
	{
		for (const RequestId &r : queue_)
			if (const Place &p = places_.at(r.requester); p.most < p.n_gen || !there(p.most_at))
				return r;
		return std::nullopt;
	}
	const std::set<RequestId, ByNumber> &queued() const { return queue_; }
	bool ended(const RequestId &r) const;
	bool computed(const RequestId &r) const { return latest(r) && computed_.count(r.requester) > 0; }	// every token written
	bool unfinished(const RequestId &r) const { return latest(r) && open_.count(r.requester) > 0; }	// it is here itself, and not that
	size_t open() const { return open_.size() + computed_.size(); }	// the requests here themselves, not ended
	int32_t tokens(const RequestId &r) const;	// how many it holds one after another from the first
	int32_t lacks_from(const RequestId &r) const;	// ... and the first step whose token it lacks (0: not even the request itself is here)
	bool lacks(const Said &s) const;		// whoever says so has the request itself, which it lacks, or more tokens
	uint32_t next() const { return next_; }		// one past the greatest number it knows of, any requester's

	// ---- the request it computes, in memory
	struct Held {
		RequestId id;
		Bytes bytes;			// the request itself, as a value (none: to come)
		Request req;			// ... read
		RequestSteps steps;
		std::map<int32_t, int32_t> tokens;	// by step
	};
	// It computes r from here on (none: no request): what the storage has of it is read, and comes as read_done says
	void compute(const std::optional<RequestId> &r);
	// r, if it is the one and the request itself is in memory
	const Held *held(const RequestId &r) const { return held_ && held_->id == r && held_->bytes ? &*held_ : nullptr; }
	bool in_memory(const Name &n) const;
	Bytes value(const Name &n) const;		// (null: not in memory)
	std::vector<Name> take_came() { return std::exchange(came_, {}); }	// what came into memory since the last call

	// ---- what it says: as written
	Said said(int32_t requester) const;		// (of one never heard of: number 0)
	// Which requester it speaks of next, besides the one whose request it computes. news: one whose mark was written
	// since it was last given here, one a call (-1: none), to whoever the node speaks to meanwhile. after: none being
	// new, to one node, the one after `last`, whom it spoke of to that node before: each whose request is here, those
	// still to compute, then those computed, and round again (-1: there is none). So it speaks of each to each node,
	// whatever the order it meets them in: to a node that speaks of a requester another answers what it knows of it, and
	// that is how one hears that a request ended whose header every other has let go of. One that has the name alone
	// holds nothing by it, and says so where it is spoken of
	int32_t news();
	int32_t after(int32_t last) const;

	// ---- what its storage has: the request itself and the tokens
	bool holds(const Name &n) const;		// written or being written
	bool read(const Name &n, bool step);		// as Logs::read and Logs::read_done
	bool read_done(const Name &n, bool ok, const std::vector<char> &bytes);
	uint64_t losses() const { return losses_; }	// counts the headers let go of (Logs::losses)

	// ---- what it holds in memory, as a node's budget counts it (Node::held_most): of the one computed, the request as
	// it came and read, and a token a position; and of each requester heard, its place
	uint64_t held_bytes() const;
	static constexpr uint64_t token_held = 48, place_held = 352;
	static uint64_t held_most(int n_ctx, int requesters)
	{
		return (uint64_t)n_ctx * (2 * sizeof(int32_t) + token_held) + (uint64_t)requesters * place_held;
	}

private:
	// Some of a request's tokens, by their places from the first: how many one after another from it, and the places of
	// the others, ascending
	struct Run {
		int32_t in_order = 0;
		std::vector<int32_t> ahead;
		bool has(int32_t i) const { return i < in_order || std::binary_search(ahead.begin(), ahead.end(), i); }
		void take(int32_t i);	// (one it has not)
	};
	// A requester's place
	struct Place {
		RequestId request;		// its latest
		bool news = false;		// in news_
		RequestMark put, written;	// what the storage was last told of it, and the last it wrote
		// once the request itself is here (n_gen 0: it is not): the step that gives its first token, and how many it is
		// to have; of its tokens those held, and of them those the storage wrote
		int32_t first = 0, n_gen = 0;
		Run held, stored;
		int32_t most_at = -1, most = 0;	// of the others, the last that said it has the most tokens of it, and how many
		explicit Place(int32_t requester) : request{ requester, 0 }, put{ request, 0, 0 }, written(put) {}
		bool has(int32_t step) const;
		bool take(int32_t step);	// false: held, or no step that gives one
		bool wrote(int32_t step);	// false: not held, or written before
	};
	// (its entry in the map, and its places in the sets and in the list of news; and who has what is lacked of its request,
	// LogsExchange::more)
	static_assert(sizeof(Place) + 48 + 2 * 48 + sizeof(RequestId) + sizeof(int32_t) + sizeof(Said) + 48 <= place_held);

	Logs &logs_;
	NodeStorage &store_;
	const int n_ctx_;
	std::map<int32_t, Place> places_;	// by requester
	// ... of those whose request is here itself: each that has every token written, or not; and the requests that lack one
	std::set<int32_t> computed_, open_;
	std::set<RequestId, ByNumber> queue_;
	std::optional<Held> held_;
	std::vector<Name> came_;
	uint32_t next_ = 1;
	std::deque<int32_t> news_;
	std::set<Name> reading_;
	uint64_t losses_ = 0;

	const Place *latest(const RequestId &r) const;	// r's place, r the latest of its requester (null: it is not)
	Place *latest(const RequestId &r) { return const_cast<Place *>(std::as_const(*this).latest(r)); }
	void take(const RequestId &r);
	bool take_request(Place &p, const std::vector<char> &bytes);
	void enter(Place &p);			// the request itself is here: among those to compute
	void note(Place &p);			// what is now to be written of it is put
	bool complete(int32_t requester);	// its last token is written: it is computed (false: not yet)
	void remember(const Name &n, Bytes bytes);	// into memory, if it is of the one computed
};

}	// namespace protocol
