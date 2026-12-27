// The request headers on a node (spec: decisions/request-queue). For each requester, the header of its latest request
// that the node has heard of: the request itself and the tokens made so far.
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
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

// A requester has one request at a time. It numbers its requests itself, each higher than every number it has heard of
// or used. So its request i says that its earlier requests have ended, and one entry per requester is enough to
// remember this for good. When its last request has ended, a requester says so with the next number, for which there is
// no request.
//
// A header holds the request itself and its tokens. What the node hears is merged by one rule: of a requester's numbers
// the highest counts, and the header and the logs of the earlier request are dropped.
//
// The node decides by what it holds, but it tells others only what its storage has written, because they rely on it. If
// the request itself is not here, it says that too.
//
// In memory are the bytes of one request, the one being computed. Of every other request there is only the name and how
// many tokens it has.
//
// The requests that are here themselves and lack a token are queued by RequestOrder, the same on every node. A node
// computes the first of them for which no live node says that it has every token; if one does, only the tokens are
// missing, and the node asks for them. Once every token is written here, the request's logs are dropped.
class RequestHeaders {
public:
	using Bytes = std::shared_ptr<const std::vector<char>>;
	using IsAlive = std::function<bool(int32_t)>;  // whether an endpoint (or no_node) is a live node
	// The request being computed, in memory.
	struct LoadedRequest {
		RequestId id;
		Bytes bytes;  // the request itself, encoded (nullptr: not here yet)
		Request request;
		RequestSteps steps;
		std::map<int32_t, int32_t> tokens;  // by step
	};

	// arrived_values: gets the name of each value that comes into memory (ChangeList::new_header_values).
	RequestHeaders(Logs &logs, NodeStorage &storage, int n_ctx, std::vector<ValueName> &arrived_values)
		: logs_(logs),
		  storage_(storage),
		  n_ctx_(n_ctx),
		  arrived_values_(arrived_values)
	{
	}
	RequestHeaders(const RequestHeaders &) = delete;
	RequestHeaders &operator=(const RequestHeaders &) = delete;

	// ---- what the node hears and receives
	// Called at process start, after Logs::restore, with what the storage holds. Drops whatever belongs to no
	// header.
	void restore(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored);
	// Merges what another node says of the requests, or a requester of its own. next_number: the sender's
	// Datagram::lowest_free_request_number.
	void merge_reports(
		int32_t sender, std::span<const RequestReport> reports, uint32_t next_number, const IsAlive &is_alive);
	// Takes the request itself or one of its tokens. Returns false if the value is not taken: it is not of the
	// requester's latest request, it is held already, it is malformed, or it is a token and the request itself is
	// not here.
	bool store_value(const ValueName &name, std::vector<char> &&bytes);
	// The storage wrote the value. Returns whether it was the request's last token, so that every token is written
	// now.
	bool record_token_written(const LogId &id, const ValueName &name);
	bool record_mark_written(const RequestMark &mark);  // false: the requester is unknown

	// ---- what the node decides by: the headers as it holds them
	// The request to compute (nullopt: none): the first in the queue for which no live node says that it has every
	// token. current: the request whose KV cache would be dropped by a switch (nullopt: none). While `current` is
	// itself to be computed, a request before it is returned only once no live node has said for `wait` that it has
	// every token of that request: such a report may still be on its way. Must be called at each reconcile, because
	// it notes when a node last said so.
	std::optional<RequestId> choose_request(
		const IsAlive &is_alive, const std::optional<RequestId> &current, uint64_t now, uint64_t wait);
	const std::set<RequestId, RequestOrder> &queued() const { return queue_; }
	bool has_ended(const RequestId &request) const;
	// Whether the request itself is here and some token is not written.
	bool is_unfinished(const RequestId &request) const;
	// How many requests are here themselves and have not ended.
	size_t held_request_count() const { return requesters_with_request_.size(); }
	int32_t consecutive_token_count(
		const RequestId &request) const;  // how many tokens it holds, consecutive from the first
	// The first step whose token is missing (0: the request itself is not here).
	int32_t first_missing_token_step(const RequestId &request) const;
	// Whether the sender of the report has something that is missing here: the request itself, or more tokens.
	bool is_behind(const RequestReport &report) const;
	// One past the highest request number that the node knows of, of any requester.
	uint32_t lowest_free_request_number() const { return lowest_free_request_number_; }

	// ---- the request being computed, in memory
	// Sets the request that is kept in memory (nullopt: none). Starts reading what the storage has of it, which
	// arrives through finish_read.
	void load_request(const std::optional<RequestId> &request);
	// The request, if it is the one in memory and the request itself has arrived (nullptr: it is not).
	const LoadedRequest *loaded_request(const RequestId &request) const;
	bool is_in_memory(const ValueName &name) const;
	Bytes find_value(const ValueName &name) const;  // nullptr: not in memory

	// ---- what the node tells others: only what is written
	RequestReport report_for(int32_t requester) const;  // number 0: the requester is unknown
	// The requester to report to a node next, after `last`, the one last reported to that node (RequestReporter).
	// It goes round the requesters whose request itself is here, first those with an unwritten token, then the
	// complete ones (no_node: there are none). Every requester has to come up with every node, because the reply is
	// how a node learns that a request has ended whose header all others have dropped. A requester known by its
	// number alone is left out: the node holds nothing of its request.
	int32_t next_requester(int32_t last) const;

	// ---- the headers in the storage
	bool is_in_storage(const ValueName &name) const;  // written or being written
	// As Logs::start_read and Logs::finish_read.
	bool start_read(const ValueName &name, bool is_for_step);
	bool finish_read(const ValueName &name, bool ok, const std::vector<char> &bytes);
	uint64_t drop_version() const { return drop_version_; }  // grows by one with each dropped header

	// Memory budget: the request being computed, encoded and decoded, with one token per position; and an entry for
	// each requester.
	uint64_t memory_bytes() const;
	static constexpr uint64_t entry_overhead = 48;  // of an entry in a map or a set, besides its value
	static constexpr uint64_t bytes_per_token = 48;
	static constexpr uint64_t bytes_per_requester = 352;
	static uint64_t max_memory_bytes(int n_ctx, int requesters)
	{
		return (uint64_t)n_ctx * (2 * sizeof(int32_t) + bytes_per_token) +
			(uint64_t)requesters * bytes_per_requester;
	}

private:
	// A set of a request's tokens, by position from the first token. The first consecutive_count are all here;
	// later_steps has the positions of the others, ascending.
	struct TokenSet {
		int32_t consecutive_count = 0;
		std::vector<int32_t> later_steps;
		bool has(int32_t position) const
		{
			return position < consecutive_count ||
				std::binary_search(later_steps.begin(), later_steps.end(), position);
		}
		void add(int32_t position);  // requires !has(position)
	};
	// What the node knows of one requester.
	struct RequesterEntry {
		RequestId request;         // the latest one
		RequestMark handed_mark;   // the mark last handed to the storage
		RequestMark written_mark;  // the mark last written
		// Set when the request itself comes: the step that yields its first token, and how many tokens it is to
		// have (0: the request itself is not here).
		int32_t first_token_step = 0;
		int32_t n_gen = 0;
		TokenSet held_tokens;
		TokenSet written_tokens;  // those of held_tokens that the storage wrote
		// Who reported the most tokens of the request, a live node before any other, and how many.
		int32_t most_tokens_at_node = no_node;
		int32_t max_reported_tokens = 0;
		// When it was last found that a live node says it has every token. 0: not looked at since the request
		// itself came, and the first look counts as such a time. choose_request keeps it up to date only for
		// the requests before the one it returns. That is enough: any other request is itself returned, or
		// skipped because a node has every token, before a request behind it is returned.
		uint64_t last_complete_elsewhere_at = 0;

		explicit RequesterEntry(int32_t requester)
			: request{ requester, 0 },
			  handed_mark{ request, 0, 0 },
			  written_mark(handed_mark)
		{
		}
		void start_request(const RequestId &next);      // `next` is the latest now; nothing of it is here yet
		bool has_request() const { return n_gen > 0; }  // the request itself is here
		bool has(int32_t step) const;
		bool add_token(int32_t step);           // false: held already, or the step yields no token
		bool mark_token_written(int32_t step);  // false: not held, or written already
	};
	// A requester in the order of next_requester: first those with an unwritten token.
	struct ReportOrder {
		bool is_complete = false;  // every token is written
		int32_t requester = no_node;
		auto operator<=>(const ReportOrder &) const = default;
	};
	// bytes_per_requester covers the entry in entries_, those in queue_ and requesters_with_request_, and the one
	// in HeaderSources. RequestReporter counts its own queue.
	static constexpr uint64_t entry_bytes = sizeof(RequesterEntry) + entry_overhead;
	static constexpr uint64_t set_entry_bytes = sizeof(RequestId) + sizeof(ReportOrder) + 2 * entry_overhead;
	static constexpr uint64_t holder_entry_bytes = sizeof(RequestReport) + entry_overhead;
	static_assert(entry_bytes + set_entry_bytes + holder_entry_bytes <= bytes_per_requester);

	// The requester's entry, if this is its latest request (nullptr: it is not).
	const RequesterEntry *find_latest(const RequestId &request) const;
	RequesterEntry *find_latest(const RequestId &request)
	{
		return const_cast<RequesterEntry *>(std::as_const(*this).find_latest(request));
	}
	void switch_to_latest_number(const RequestId &request);
	// The only place where a header is dropped from the storage.
	void drop_header(const LogId &id) { storage_.drop_log(id); }
	bool fill_entry_from(RequesterEntry &entry, const std::vector<char> &bytes);
	bool store_token(RequesterEntry &entry, const ValueName &name, const std::vector<char> &bytes);
	void add_to_queue(const RequesterEntry &entry);  // requires that the request itself is here
	void write_mark(RequesterEntry &entry);          // hands the mark to the storage, if it has changed
	// If every token is written, marks the request as complete and drops its logs. Returns whether it did.
	bool complete_if_all_written(const RequesterEntry &entry);
	void keep_in_memory(const ValueName &name, Bytes bytes);  // if it is of the request being computed

	Logs &logs_;
	NodeStorage &storage_;
	const int n_ctx_;
	std::map<int32_t, RequesterEntry> entries_;      // by requester
	std::set<ReportOrder> requesters_with_request_;  // whose latest request itself is here
	// the requests that are here and lack a token, in the order they are computed
	std::set<RequestId, RequestOrder> queue_;
	std::optional<LoadedRequest> loaded_;
	std::vector<ValueName> &arrived_values_;
	uint32_t lowest_free_request_number_ = 1;
	std::set<ValueName> reading_;
	uint64_t drop_version_ = 0;
};

}  // namespace protocol
