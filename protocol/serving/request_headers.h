// The request headers of a node (spec/decisions/request-queue): for each requester, its latest request that the node
// has heard of, and that request's tokens.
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

#include "common/find_in.h"
#include "protocol/base/bytes.h"
#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/io/storage.h"
#include "protocol/serving/log.h"

namespace protocol {

// A requester has one request at a time, and numbers each higher than the one before. So of a requester's numbers the
// highest counts: hearing it ends the earlier requests, whose header and logs are dropped. After its last request a
// requester says one more number, for which there is no request.
//
// The node decides by what it holds, but reports only what its storage has written, so that what it said is still true
// after a restart.
class RequestHeaders {
public:
	using IsAlive = std::function<bool(int32_t)>;  // whether an endpoint (or no_node) is a live node
	// The request that is kept in memory (load_request).
	struct LoadedRequest {
		RequestId id;
		SharedBytes bytes;  // the request itself, encoded (nullptr: not here yet)
		Request request;
		RequestSteps steps;
		std::map<int32_t, int32_t> tokens;  // by step
	};

	// arrived_values: gets the name of each value that comes into memory (ChangeList::new_header_values).
	RequestHeaders(Logs &logs, NodeStorage &storage, int n_ctx, std::vector<ValueName> &arrived_values);
	RequestHeaders(const RequestHeaders &) = delete;
	RequestHeaders &operator=(const RequestHeaders &) = delete;

	// ---- what the node hears and receives
	// Called at process start, after Logs::restore. Drops from the storage the headers that no mark says are here,
	// and the logs of every request that is not unfinished.
	void restore(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored);
	// Merges what an endpoint reports: a node, or a requester of its own request. lowest_free_number: the sender's
	// Datagram::lowest_free_request_number. is_latest_word: the sender said nothing later that came already. How
	// many tokens it holds is taken of such a word alone; the numbers it names are taken of any, since they only
	// rise.
	void merge_reports(int32_t sender, std::span<const RequestReport> reports, uint32_t lowest_free_number,
		bool is_latest_word, const IsAlive &is_alive);
	// Takes the request itself or one of its tokens. False: it is not of the requester's latest request, it is held
	// already, it is malformed or does not fit (request_fits), or it is a token and the request itself is not here.
	bool put_value(const ValueName &name, std::vector<char> &&bytes);
	// The storage has written a value of log `id`. When it is the last of the request's tokens, drops the request's
	// logs and returns true.
	bool record_token_written(const LogId &id, const ValueName &name);
	// The storage has written a mark. request_queued: it says the request itself is here, which now counts as here.
	enum class MarkEffect : uint8_t { unknown_requester, noted, request_queued };
	MarkEffect record_mark_written(const RequestMark &mark);

	// ---- what the node decides by: the headers as it holds them
	// The request to compute: the first in the queue of which no live node says that it has every token (nullopt:
	// none). current: the request whose KV cache a switch would drop (nullopt: none). While `current` is itself to
	// be computed, a request before it is returned only once no live node has said so of that request for `wait`,
	// because such a report may still be on its way. Must be called at each reconcile: it notes when a node last
	// said so.
	std::optional<RequestId> choose_request(
		const IsAlive &is_alive, const std::optional<RequestId> &current, Time now, Duration wait);
	// The requests that are here themselves, the mark that says so written, and lack a token.
	const std::set<RequestId, RequestOrder> &queued() const { return queue_; }
	// Whether the request itself is here, its mark written, and some token is not written.
	bool is_unfinished(const RequestId &request) const;
	// Grows whenever is_unfinished may answer otherwise, of any request. Cached results use it as a key.
	uint64_t unfinished_version() const { return unfinished_version_; }
	// How many requests are here themselves and have not ended.
	size_t held_request_count() const { return requesters_with_request_.size(); }
	int32_t consecutive_token_count(
		const RequestId &request) const;  // how many tokens it holds, consecutive from the first
	// The first step whose token is missing (nullopt: the request itself is not here).
	std::optional<int32_t> first_missing_token_step(const RequestId &request) const;
	// The step of the last token here without a gap from the first (before_first_step: none).
	int32_t last_token_step(const RequestId &request) const;
	// Whether the sender of the report has something that is missing here: the request itself, or more tokens.
	// False for a request that is not the requester's latest here.
	bool is_behind(const RequestReport &report) const;
	// One past the highest request number that the node knows of, of any requester.
	uint32_t lowest_free_request_number() const { return lowest_free_request_number_; }

	// ---- the request being computed, in memory
	// Sets the request that is kept in memory (nullopt: none). Starts reading what the storage has of it, which
	// arrives through finish_read.
	void load_request(const std::optional<RequestId> &request);
	// nullptr: another request is kept in memory, or the request itself has not arrived yet
	const LoadedRequest *loaded_request(const RequestId &request) const;
	bool is_in_memory(const ValueName &name) const;
	SharedBytes find_value(const ValueName &name) const;  // nullptr: not in memory

	// ---- what the node tells others: only what is written
	RequestReport report_for(int32_t requester) const;  // number 0: the requester is unknown
	// The requester whose turn it is after `last` (no_node: there is none). The turns go round the requesters whose
	// request itself is here, by requester: where one stands does not change as its tokens are written, so none is
	// passed over. A complete one has its turn too: the node learns that a request has ended when it reports it to
	// a node that knows a higher number.
	int32_t next_requester(int32_t last) const;

	// ---- the headers in the storage
	bool is_in_storage(const ValueName &name) const;  // written or being written
	// As Logs::start_read and Logs::finish_read.
	bool start_read(const ValueName &name, Priority priority);
	bool finish_read(const ValueName &name, bool ok, const std::vector<char> &bytes);
	uint64_t drop_version() const { return drop_version_; }  // grows by one with each dropped header

	// What the request in memory takes: encoded, decoded, and its tokens.
	uint64_t memory_bytes() const;
	static constexpr uint64_t entry_overhead = 48;  // of an entry in a map or a set, besides its value
	static constexpr uint64_t bytes_per_token = 48;
	static constexpr uint64_t bytes_per_requester = 352;
	// Memory budget: one request of n_ctx positions with a token for each, and an entry for each requester.
	static uint64_t max_memory_bytes(int n_ctx, int requesters)
	{
		return static_cast<uint64_t>(n_ctx) * (2 * sizeof(int32_t) + bytes_per_token) +
			static_cast<uint64_t>(requesters) * bytes_per_requester;
	}

private:
	// A set of a request's tokens by position, 0 for its first token. All positions below consecutive_count are in
	// it. later_positions has the positions of the others, ascending.
	struct TokenSet {
		int32_t consecutive_count = 0;
		std::vector<int32_t> later_positions;
		bool has(int32_t position) const
		{
			return position < consecutive_count ||
				std::binary_search(later_positions.begin(), later_positions.end(), position);
		}
		void add(int32_t position);  // requires !has(position)
	};
	// What the node knows of one requester.
	struct RequesterEntry {
		RequestId request;         // the latest one
		RequestMark written_mark;  // the mark that the storage last wrote
		// Set when the request itself comes: the step that yields its first token, and how many tokens it is to
		// have (0: the request itself is not here).
		int32_t first_token_step = 0;
		int32_t n_gen = 0;
		TokenSet held_tokens;
		TokenSet written_tokens;
		// The endpoint that is taken to have the most tokens of the request, and how many it last reported
		// (merge_reports).
		int32_t most_tokens_at_node = no_node;
		int32_t max_reported_tokens = 0;
		// When choose_request last found that a live node has every token. The first look counts as such a time
		// (no_time: not looked at yet). Kept up to date only for the requests before the one that
		// choose_request returns.
		Time last_complete_elsewhere_at;

		explicit RequesterEntry(int32_t requester)
			: request{ requester, 0 },
			  written_mark{ request, 0, 0 }
		{
		}
		void start_request(const RequestId &next);      // nothing of `next` is here yet
		bool has_request() const { return n_gen > 0; }  // the request itself is here
		bool has(int32_t step) const;
		bool add_token(int32_t step);             // false: held already, or the step yields no token
		bool record_token_written(int32_t step);  // false: not held, or written already
	};
	// bytes_per_requester covers the entry in entries_, those in queue_ and requesters_with_request_, and the one
	// in HeaderSources.
	static constexpr uint64_t entry_bytes = sizeof(RequesterEntry) + entry_overhead;
	static constexpr uint64_t set_entry_bytes =
		sizeof(RequestId) + sizeof(std::pair<const int32_t, bool>) + 2 * entry_overhead;
	static constexpr uint64_t holder_entry_bytes = sizeof(RequestReport) + entry_overhead;
	static_assert(entry_bytes + set_entry_bytes + holder_entry_bytes <= bytes_per_requester);

	// The requester's entry, if this is its latest request (nullptr: it is not).
	template <class Self> auto *find_latest(this Self &self, const RequestId &request)
	{
		auto *entry = common::find_in(self.entries_, request.requester);
		return entry && entry->request == request ? entry : nullptr;
	}
	// The node has heard of the request. If its number is the highest of its requester, the earlier requests have
	// ended, and their header and logs are dropped.
	void switch_to_latest_number(const RequestId &request);
	void drop_header(const LogId &id) { storage_.drop_log(id); }
	bool fill_entry_from(RequesterEntry &entry, const std::vector<char> &bytes);
	bool put_token(RequesterEntry &entry, const ValueName &name, const std::vector<char> &bytes);
	void add_to_queue(const RequesterEntry &entry);  // requires the request itself here and its mark written
	// Hands the entry's mark to the storage: the request, and whether it is here. Each caller has just changed one
	// of the two.
	void write_mark(const RequesterEntry &entry);
	// If every token is written, marks the request as complete and drops its logs. Returns whether it did.
	bool complete_if_all_written(const RequesterEntry &entry);
	void keep_in_memory(const ValueName &name, SharedBytes bytes);  // if it is of the request being computed

	Logs &logs_;
	NodeStorage &storage_;
	const int n_ctx_;
	std::map<int32_t, RequesterEntry> entries_;  // by requester
	// whose latest request itself is here: whether every token of it is written
	enum class TokensWritten : uint8_t { some_missing, all };
	std::map<int32_t, TokensWritten> requesters_with_request_;
	uint64_t unfinished_version_ = 0;
	std::set<RequestId, RequestOrder> queue_;
	std::optional<LoadedRequest> loaded_;
	std::vector<ValueName> &arrived_values_;
	uint32_t lowest_free_request_number_ = 1;
	std::map<ValueName, Priority> reading_;  // the highest priority at which a read is in progress
	uint64_t drop_version_ = 0;
};

}  // namespace protocol
