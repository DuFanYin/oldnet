// Chooses which requests this node reports to which endpoint (make_reports). A requester whose mark was just written is
// news: it is reported to every node for a refresh interval. Without news, each node is told of the requesters in turn.
// What other nodes have said is kept elsewhere (PeerRecord::last_reported_requester, RequestHeaders).
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/serving/request_headers.h"

namespace protocol {

class RequestReporter {
public:
	// What another node last said of the requests.
	struct PeerRequests {
		int32_t computing_requester = no_node;      // of the request it computes (no_node: none)
		int32_t last_reported_requester = no_node;  // last reported in its turn (no_node: none yet)
	};
	struct Reports {
		std::vector<RequestReport> request_reports;
		uint32_t lowest_free_request_number = 0;  // Datagram::lowest_free_request_number
	};

	explicit RequestReporter(int32_t node_count)
		: last_reported_((size_t)node_count, no_node)
	{
	}

	// A requester's mark was written. It is queued once, however many of its marks are written before it becomes
	// the news.
	void add_news(int32_t requester)
	{
		if (std::find(news_queue_.begin(), news_queue_.end(), requester) == news_queue_.end())
			news_queue_.push_back(requester);
	}
	// Takes the next requester from the queue as the news (none, if the queue is empty), once the current news has
	// been reported for a refresh interval; at once if there is no news.
	void update_news(uint64_t now, uint64_t refresh_interval);
	// A node was heard. Until then this node cannot tell a requester how high the request numbers are.
	void record_node_heard() { has_heard_node_ = true; }

	// What to report to `endpoint`; an endpoint past the nodes is a requester. Each requester comes at most
	// once.
	//
	// To a node:
	// - the requester in its turn (take_requester_for);
	// - own_requester, whose request this node computes;
	// - the requester whose request that node computes. If that is reported already, or there is none, the one
	//   which that node last reported in its turn. So a node that still speaks of an ended request is told that it
	//   has ended.
	// To a requester: its own request, and lowest_free_request_number, which is 0 until this node has heard another
	// node.
	//
	// peer_requests: what that node said (nullopt: this node has no record of it).
	Reports make_reports(int32_t endpoint, const std::optional<PeerRequests> &peer_requests, int32_t own_requester,
		const RequestHeaders &headers);

	// Memory budget: for each node, the requester last reported to it; for each requester, its place in the queue.
	static uint64_t max_memory_bytes(int32_t node_count, int requesters)
	{
		return ((uint64_t)node_count + (uint64_t)requesters) * sizeof(int32_t);
	}

private:
	// The requester to report to `node` in its turn (no_node: none): the news; without news, the one after the
	// requester last reported to that node (RequestHeaders::next_requester). Both skip own_requester, which is
	// reported anyway (no_node: this node computes none). remembers_turn: this node has a record of `node`. Only
	// then is the turn remembered; an unknown node is told of the first requester each time.
	int32_t take_requester_for(
		int32_t node, bool remembers_turn, int32_t own_requester, const RequestHeaders &headers);

	// the requesters waiting to be the news, in the order their marks were written
	std::deque<int32_t> news_queue_;
	int32_t news_requester_ = no_node;  // the current news (no_node: none)
	uint64_t news_since_ = 0;           // when it became the news
	bool has_heard_node_ = false;
	// By node: the requester last reported to it in its turn (no_node: none yet).
	std::vector<int32_t> last_reported_;
};

}  // namespace protocol
