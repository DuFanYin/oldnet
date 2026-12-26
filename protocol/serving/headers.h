// The headers of the requests in a node (spec/2-decisions/queue): of each requester, the latest of its requests the node
// heard of. A requester has one request at a time and numbers them upwards, so its request i says that those before it
// ended, and one place a requester remembers for good what every one of them ended.
//
// A header is the request's row, that is the epoch it was admitted under, the request itself, and the tokens made of
// it. It is made of what the node hears (the other nodes, the requesters, the request itself and tokens that come) and
// only grows: rows of one request join to the smaller epoch, a later request takes the place of an earlier, ended stays
// ended. The node decides by its headers as it holds them; it says, and is counted for, what is written in its storage
// (NodeStorage: the request itself and the tokens in the header's log, the rest in the request's mark). A row counts
// only with the request itself, for whoever would compute it as for whoever is told of it.
//
// The bytes are the storage's. In memory are those of one request alone, the one the node computes (compute, held); of
// each other, however many queue or are computed, here is no more than its row and how many tokens it has.
//
// The requests with a row and not ended, their last token not made, queue, and every node computes the first of them:
// the smallest epoch, then the smallest name. Which one it is is the headers' alone to say, to every node alike.
//
// Of a request ended, the header and the logs (Logs) go; of one whose every token is written here, the logs. Nothing
// here knows of a lane, a run or the coordinator's role, nor who gives the rows.
#pragma once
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

	// What a node says of a requester: its latest request the node has a row of, and how many of its tokens, one after
	// another from the first, the node holds; or, ended, that its requests through this one ended
	struct Said {
		RequestId request;
		uint32_t epoch = 0;
		bool ended = false;
		int32_t tokens = 0;
		bool operator==(const Said &) const = default;
	};

	// ---- what it is made of
	// as the process starts, the logs found (Logs::found): what the storage holds; what of it is of no header goes
	void found(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored);
	void hear(std::span<const Said> said, uint32_t top);	// of another node: with the greatest epoch it has seen
	// a requester's own word, of the request it wants; or that it took every token of it. It says no epoch: a row is
	// heard of nodes alone
	void hear_requester(const RequestId &r, bool ended);
	uint32_t give(const RequestId &r);	// a row, the next epoch's (0: none to give: it has one, ended, or is not here)
	// the request itself, or a token of it, comes (false: not wanted, or no such)
	bool put(const Name &n, std::vector<char> &&bytes);
	bool wrote(const LogId &id, const Name &n);	// the storage answers (whether that was the last token of a request: computed)
	void wrote(const RequestMark &m);

	// ---- what the node decides by: the headers as it holds them
	std::optional<Admission> first() const;		// the request to compute (none: nothing is queued)
	std::vector<Admission> queued() const;		// the queue, in its order
	std::vector<RequestId> lacking() const;		// a row, and not the request itself: to be asked for
	bool wants(const RequestId &r) const;		// not ended, no row and not the request itself: whoever is to give it a row asks
	bool ended(const RequestId &r) const;
	bool computed(const RequestId &r) const { return live(r) && computed_.count(r.requester) > 0; }	// not ended, every token written
	int32_t tokens(const RequestId &r) const;	// how many it holds one after another from the first
	int32_t lacks_from(const RequestId &r) const;	// ... and the first step whose token it lacks (0: not even the request itself is here)
	uint32_t top() const { return top_; }		// the greatest epoch it has seen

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
	Said said(int32_t requester) const;		// (of one never heard of: that its requests through 0 ended)
	uint32_t said_top() const { return said_top_; }
	// Which requester it speaks of next, besides the one whose request it computes. news: one whose mark was written
	// since it was last given here, one a call (-1: none), to whoever the node speaks to meanwhile. after: none being
	// new, to one node, the one after `last`, whom it spoke of to that node before: each whose request is not ended
	// here, those still to compute, then those computed, and round again (-1: there is none). So it speaks of each to
	// each node, whatever the order it meets them in: to a node that speaks of a requester another answers what it
	// knows of it, and that is how one hears that a request ended whose header every other has let go of, whether it
	// was computed here or the request itself never came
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
	static constexpr uint64_t token_held = 48, place_held = 272;
	static uint64_t held_most(int n_ctx, int requesters)
	{
		return (uint64_t)n_ctx * (2 * sizeof(int32_t) + token_held) + (uint64_t)requesters * place_held;
	}

private:
	// A requester's place: as its requests through 0 ended, until one is heard of
	struct Place {
		RequestId request;
		uint32_t epoch = 0;		// its row's (0: none)
		bool ended = true;
		bool news = false;		// in news_
		RequestMark put, written;	// what the storage was last told of it, and the last it wrote
		// once the request itself is here (n_gen 0: it is not): the step that gives its first token, and how many it is
		// to have; of the tokens held, how many one after another from the first, and the steps of the others,
		// ascending; and how many of all of them are not written yet
		int32_t first = 0, n_gen = 0, in_order = 0, unwritten = 0;
		std::vector<int32_t> ahead;
		explicit Place(int32_t requester) : request{ requester, 0 }, put{ request, 0, true, 0, 0, 0 }, written(put) {}
		bool has(int32_t step) const;
		bool take(int32_t step);	// false: held, or no step that gives one
	};
	// (its entry in the map, and its places in a set and in the list of news)
	static_assert(sizeof(Place) + 48 + 2 * 48 <= place_held);

	Logs &logs_;
	NodeStorage &store_;
	const int n_ctx_;
	std::map<int32_t, Place> places_;	// by requester
	std::set<int32_t> open_;		// ... those with a row, or with the request itself, not ended nor computed
	std::set<int32_t> computed_;		// ... those with every token written, not ended
	std::optional<Held> held_;
	std::vector<Name> came_;
	uint32_t top_ = 0, put_top_ = 0, said_top_ = 0;	// the greatest epoch: seen, told to the storage, written
	std::deque<int32_t> news_;
	std::set<Name> reading_;
	uint64_t losses_ = 0;

	const Place *live(const RequestId &r) const;	// r's place, r the latest and not ended (null: none)
	Place *live(const RequestId &r) { return const_cast<Place *>(std::as_const(*this).live(r)); }
	void take(const RequestId &r, uint32_t epoch, bool ended);
	bool take_request(Place &p, const std::vector<char> &bytes);
	void note(int32_t requester);		// what is now to be written of it is put
	void note_top();
	bool complete(int32_t requester);	// its last token is written: it is computed (false: not yet)
	void remember(const Name &n, Bytes bytes);	// into memory, if it is of the one computed
};

}	// namespace protocol
