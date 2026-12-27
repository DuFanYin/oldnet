// The headers of the requests on a node (spec: 2-decisions/queue): per requester, the latest of its requests the node
// has heard of, with the request itself and the tokens made of it. In memory are the bytes of one request only, the one
// the node computes; the rest is the storage's.
#pragma once
#include <algorithm>
#include <cstdint>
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

// A requester has one request at a time and numbers them itself, each past every number it heard of and used, so its
// number i says that those before it ended, and one place a requester remembers for good what every one of them ended.
// That its last request ended it says by the number after, under which there is no request.
//
// A header is the request itself and the tokens made of it. It is built from what the node hears (the other nodes, the
// requesters, the request and tokens that arrive) by one rule: of a requester's numbers the greater stands, and the
// header and the logs of the one before are dropped. The node decides by its headers as it holds them; it says, and is
// counted on for, only what is written in its storage (NodeStorage: the request and the tokens in the header's log, the
// rest in the request's mark). Of a number whose request itself is not here, it says so.
//
// The bytes are the storage's. In memory are those of one request only, the one the node computes (compute, held); of
// every other, however many are queued or computed, there is no more than its name and how many tokens it has.
//
// The requests that are here themselves and lack a token queue in the order of their numbers (ByNumber), the same on
// every node. A node computes the first of them, except one that a present node says it has every token of: of that one
// it lacks only the tokens, and asks for them. That none says so may only not have been heard yet, so it stands for a
// timeout before a KV cache is dropped on it (first).
//
// Once every token of a request is written here, its logs (Logs) are dropped. Nothing here knows of a lane or a run.
class Headers {
public:
	using Bytes = std::shared_ptr<const std::vector<char>>;
	// came: where each name that comes into memory is appended (Changes::header)
	Headers(Logs &logs, NodeStorage &store, int n_ctx, std::vector<Name> &came) : logs_(logs), store_(store), n_ctx_(n_ctx), came_(came) {}
	Headers(const Headers &) = delete;
	Headers &operator=(const Headers &) = delete;

	using Said = RequestSaid;

	// ---- what it is made of
	// At process start, after Logs::found: what the storage holds. What of it belongs to no header is dropped.
	void found(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored);
	// What another node says of the requests, or a requester of its own. next: one past the greatest number the
	// sender knows of (Datagram::next). is_there(x): x is a node, and present (x: any endpoint, or -1).
	template <class IsThere> void hear(int32_t from, std::span<const Said> said, uint32_t next, IsThere is_there)
	{
		next_ = std::max(next_, next);
		for (const Said &s : said) {
			take(s.request);
			const auto i = places_.find(s.request.requester);
			if (i == places_.end())
				continue;
			Place &p = i->second;
			const int32_t has = s.request == p.request ? std::max(s.tokens, 0) : 0;
			// of those that say as many the last stands, but none that is gone in the place of a present node
			if (has > p.most || from == p.most_at || (has == p.most && (is_there(from) || !is_there(p.most_at))))
				p.most_at = from, p.most = has;
		}
	}
	// The request itself, or one of its tokens, arrives (false: not taken: not its requester's latest, held
	// already, or malformed).
	bool put(const Name &n, std::vector<char> &&bytes);
	// the storage wrote it; returns whether that was the last token of its request (it is computed)
	bool wrote(const LogId &id, const Name &n);
	bool wrote(const RequestMark &m);	// false: of a requester it knows nothing of

	// ---- what the node decides by: the headers as it holds them
	// The request to compute (nullopt: there is none): the first in the queue that no present node says it has
	// every token of (is_there: as for hear). kept: the request whose KV cache would be dropped for another
	// (nullopt: none). While that one is itself to be computed, one before it is returned only once no present node
	// has said for `wait` that it has every token of it. Call it at each settle: it notes when one last said so.
	template <class IsThere> std::optional<RequestId> first(IsThere is_there, const std::optional<RequestId> &kept, uint64_t now, uint64_t wait)
	{
		const auto whole_elsewhere = [&](const Place &p) { return p.most >= p.n_gen && is_there(p.most_at); };
		const bool keeps = kept && queue_.count(*kept) > 0 && !whole_elsewhere(places_.at(kept->requester));
		for (const RequestId &r : queue_) {
			Place &p = places_.at(r.requester);
			if (whole_elsewhere(p)) {
				p.none_since = now;
				continue;
			}
			if (p.none_since == 0)
				p.none_since = now;
			if (!keeps || r == *kept || now - p.none_since >= wait)
				return r;
		}
		return std::nullopt;
	}
	const std::set<RequestId, ByNumber> &queued() const { return queue_; }
	bool ended(const RequestId &r) const;
	// every token is written
	bool computed(const RequestId &r) const { return latest(r) && computed_.count(r.requester) > 0; }
	// the request itself is here, and not every token is written
	bool unfinished(const RequestId &r) const { return latest(r) && open_.count(r.requester) > 0; }
	size_t open() const { return open_.size() + computed_.size(); }	// the requests here themselves, not ended
	int32_t tokens(const RequestId &r) const;	// how many tokens it holds, consecutive from the first
	// the first step whose token it lacks (0: not even the request itself is here)
	int32_t lacks_from(const RequestId &r) const;
	// whoever says s has the request itself, which this node lacks, or more tokens
	bool lacks(const Said &s) const;
	uint32_t next() const { return next_; }		// one past the greatest number it knows of, any requester's

	// ---- the request it computes, in memory
	struct Held {
		RequestId id;
		Bytes bytes;			// the request itself, as a value (null: not here yet)
		Request req;			// ... decoded
		RequestSteps steps;
		std::map<int32_t, int32_t> tokens;	// by step
	};
	// The node computes r from now on (nullopt: no request). What the storage has of r is read, and arrives through
	// read_done.
	void compute(const std::optional<RequestId> &r);
	// r's header, if r is the request computed and the request itself is in memory
	const Held *held(const RequestId &r) const { return held_ && held_->id == r && held_->bytes ? &*held_ : nullptr; }
	bool in_memory(const Name &n) const;
	Bytes value(const Name &n) const;		// nullptr: not in memory

	// ---- what it says: as written
	Said said(int32_t requester) const;		// for a requester never heard of: number 0
	// Which requester to speak of to one node next, besides the one whose request it computes and the one whose
	// mark was just written (Told): the one after `last`, the requester it spoke of to that node before. The round
	// has each requester whose request is here: those still to compute, then those computed, then round again (-1:
	// there is none). So it speaks of each requester to each node, whatever the order it meets them in. A node
	// spoken to of a requester answers what it knows of it, and that is how a node hears that a request ended whose
	// header every other node has dropped. A node that has the name alone holds nothing by it, and says so where it
	// is spoken of.
	int32_t after(int32_t last) const;

	// ---- what its storage has: the request itself and the tokens
	bool holds(const Name &n) const;		// written or being written
	bool read(const Name &n, bool step);		// as Logs::read and Logs::read_done
	bool read_done(const Name &n, bool ok, const std::vector<char> &bytes);
	uint64_t losses() const { return losses_; }	// counts the headers dropped (as Logs::losses)

	// Memory budget (Node::held_most): for the request computed, the request as it came and decoded, and one token
	// per position; for each requester heard, its place.
	uint64_t held_bytes() const;
	static constexpr uint64_t token_held = 48, place_held = 352;
	static uint64_t held_most(int n_ctx, int requesters)
	{
		return (uint64_t)n_ctx * (2 * sizeof(int32_t) + token_held) + (uint64_t)requesters * place_held;
	}

private:
	// A set of a request's tokens, by position from the first: how many are consecutive from the first (in_order),
	// and the positions of the others, ascending (ahead).
	struct Run {
		int32_t in_order = 0;
		std::vector<int32_t> ahead;
		bool has(int32_t i) const { return i < in_order || std::binary_search(ahead.begin(), ahead.end(), i); }
		void take(int32_t i);	// precondition: !has(i)
	};
	// A requester's place
	struct Place {
		RequestId request;		// its latest request
		RequestMark put, written;	// the mark last handed to the storage, and the last one it wrote
		// Once the request itself is here (n_gen 0: it is not): the step that gives its first token, and how
		// many tokens it is to have; then the tokens held, and of those the ones the storage wrote.
		int32_t first = 0, n_gen = 0;
		Run held, stored;
		int32_t most_at = -1, most = 0;	// who said it has the most tokens of it, a present node before others, and how many
		// Since when no present node says it has every token of it (0: not looked at since the request itself
		// came). Kept up by `first` for the requests before the one it returns; one behind that is returned
		// itself, or passed for being whole elsewhere, before another after it is.
		uint64_t none_since = 0;
		explicit Place(int32_t requester) : request{ requester, 0 }, put{ request, 0, 0 }, written(put) {}
		bool has(int32_t step) const;
		bool take(int32_t step);	// false: held already, or no step that gives a token
		bool wrote(int32_t step);	// false: not held, or written before
	};
	// place_held covers a place, its map entry, its places in the sets, and who has what its request lacks
	// (HeadersWanted). Its place in the queue of news is counted by Told.
	static_assert(sizeof(Place) + 48 + 2 * 48 + sizeof(RequestId) + sizeof(int32_t) + sizeof(Said) + 48 <= place_held);

	Logs &logs_;
	NodeStorage &store_;
	const int n_ctx_;
	std::map<int32_t, Place> places_;	// by requester
	// The requesters whose request is here itself: computed_ with every token written, open_ otherwise. queue_: the
	// requests here that lack a token, in the order they are computed.
	std::set<int32_t> computed_, open_;
	std::set<RequestId, ByNumber> queue_;
	std::optional<Held> held_;
	std::vector<Name> &came_;
	uint32_t next_ = 1;
	std::set<Name> reading_;
	uint64_t losses_ = 0;

	// r's place if r is its requester's latest request (nullptr: it is not)
	const Place *latest(const RequestId &r) const;
	Place *latest(const RequestId &r) { return const_cast<Place *>(std::as_const(*this).latest(r)); }
	void take(const RequestId &r);
	// the only place a header's log in the storage is dropped
	void drop_stored(const LogId &id) { store_.log_drop(id); }
	bool take_request(Place &p, const std::vector<char> &bytes);
	void enter(Place &p);			// the request itself is here: it is among those to compute
	void note(Place &p);			// its mark, if it changed, is handed to the storage
	bool complete(int32_t requester);	// its last token is written: it is computed (false: not yet)
	void remember(const Name &n, Bytes bytes);	// into memory, if it is of the request computed
};

}	// namespace protocol
