// Chooses which requests this node reports to which endpoint (make_reports). A requester whose mark was just written is
// news, which every node is told for a refresh interval. Without news, each node is told of the requesters in turn.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

#include "protocol/base/memory.h"
#include "protocol/base/names.h"
#include "protocol/serving/request_headers.h"

namespace protocol {

class RequestReporter {
public:
	// What another node last said of the requests.
	struct PeerRequests {
		int32_t computing_requester = no_node;      // of the request it computes (no_node: none)
		int32_t last_reported_requester = no_node;  // the first of its last reports (no_node: none yet)
	};
	struct Reports {
		std::vector<RequestReport> request_reports;
		uint32_t lowest_free_request_number = 0;  // Datagram::lowest_free_request_number
	};

	explicit RequestReporter(int32_t node_count)
		: last_reported_(node_count, no_node)
	{
	}

	// A mark of the requester was written. A requester is in the queue at most once.
	void add_news(int32_t requester)
	{
		if (std::find(news_queue_.begin(), news_queue_.end(), requester) == news_queue_.end())
			news_queue_.push_back(requester);
	}
	// Takes the next requester in the queue as the news (none if the queue is empty), once the current news has
	// been told for a refresh interval; at once if there is none.
	void update_news(Time now, Duration refresh_interval);
	void record_node_heard() { has_heard_node_ = true; }

	// What to report to `endpoint`, each requester at most once. An endpoint past the nodes is a requester.
	//
	// To a node:
	// - the requester in its turn (take_requester_for);
	// - own_requester, whose request this node computes;
	// - the requester whose request that node computes or, if there is none or it is reported already, the first
	//   that it last reported. So a node that still speaks of an ended request is told that it has ended.
	//
	// To a requester: its own request, and lowest_free_request_number, which is 0 until this node has heard another
	// node (record_node_heard).
	//
	// peer_requests: what that node said (nullopt: this node has no record of it).
	Reports make_reports(int32_t endpoint, const std::optional<PeerRequests> &peer_requests, int32_t own_requester,
		const RequestHeaders &headers);

	// Memory budget: for each node, the requester last reported to it; for each requester, its place in the queue;
	// and what the queue takes when it is empty, its first block and its map.
	static uint64_t max_memory_bytes(int32_t node_count, int requesters)
	{
		return (static_cast<uint64_t>(node_count) + static_cast<uint64_t>(requesters)) * sizeof(int32_t) +
			allocated_bytes(512) + allocated_bytes(8 * sizeof(void *));
	}

private:
	// The requester to report to `node` in its turn (no_node: none): the news, or else the one after the requester
	// last reported to that node (RequestHeaders::next_requester). own_requester is passed over if there is
	// another, because it is reported anyway (no_node: this node computes none). remembers_requester: this node has
	// a record of `node`. An unknown node is told of the first requester each time.
	int32_t take_requester_for(
		int32_t node, bool remembers_requester, int32_t own_requester, const RequestHeaders &headers);

	// waiting to be the news, in the order their marks were written
	std::deque<int32_t> news_queue_;
	int32_t news_requester_ = no_node;  // no_node: none
	Time news_since_;                   // when it became the news
	bool has_heard_node_ = false;
	// By node: the requester last reported to it in its turn (no_node: none yet).
	IndexedVector<int32_t> last_reported_;
};

}  // namespace protocol
