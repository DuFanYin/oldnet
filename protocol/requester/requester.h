// The endpoint outside the nodes that submits one request and collects its tokens. It decides nothing for the nodes.
// Like the rest of the protocol it does no I/O and reads no clock.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"
#include "protocol/io/network.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// It picks its request's number itself: above the highest number a node reports (Datagram::lowest_free_request_number),
// and above every number it used before. So the request queues behind the earlier ones. It repeats the request until
// required_writers nodes have each said that they wrote it; a node speaks only for itself. From then on the request is
// accepted: the nodes keep it, and nothing waits for the requester.
//
// It fetches the tokens by name, in order, from nodes that hold them. Once it has them all, it announces its next
// number, which names no request, until as many nodes wrote that. By it they know that this request ended. If every
// node lost the request, they learn of it again from what the requester keeps saying, and fetch it from the requester.
//
// Its numbers only grow, across all its processes, so a number tells the nodes that all lower ones ended. If a node
// knows a higher number of this requester than the one it says, the request counts as ended (is_superseded).
class Requester {
public:
	// layout, model: the same as the nodes have. id: its endpoint (Layout::is_requester).
	Requester(const Layout &layout, const ModelShape &model, const Settings &settings, NodeNetwork &network, int id,
		std::vector<int32_t> prompt, int n_gen);
	Requester(const Requester &) = delete;
	Requester &operator=(const Requester &) = delete;

	// If attached, the ask for a token that no node is said to hold goes to a node for which this is true, if there
	// is one, and is kept there. Otherwise the candidates are asked in rotation. peer: what the node says.
	using WillProduce = bool (*)(const Graph &graph, int32_t node, const PeerRecord &peer, const ValueName &token);
	void set_producer_forecast(WillProduce will_produce) { will_produce_ = will_produce; }

	// ---- events
	// last_used_number: the highest number any of its processes used (0: none)
	void start(uint64_t now, uint32_t last_used_number);
	void receive_datagram(uint64_t now, int from, std::vector<char> &&bytes);
	void tick(uint64_t now);
	uint64_t tick_ns() const { return timing.tick_interval; }

	const Layout &layout;
	const GroupConfig config;
	const Timing timing;
	const uint32_t group_id;
	const int id;
	const RequestId &request_id;  // its request's (number 0: none yet)

	// ---- read by the simulator and the runtime
	struct ReceivedTokens {
		std::vector<int32_t> tokens;       // the tokens generated, in order
		std::vector<uint64_t> arrived_at;  // when each came
	};
	const Request &request() const { return request_; }
	const ReceivedTokens &tokens() const { return tokens_; }
	// false after start(): the request does not fit (request_fits)
	bool has_started() const { return has_started_; }
	bool has_all_tokens() const { return has_started_ && (int)tokens_.tokens.size() >= request_.n_gen; }
	uint32_t highest_used_number() const { return highest_used_number_; }  // the highest number it has used
	// enough nodes wrote the request: it is theirs to keep
	bool is_accepted() const { return writers_of_announced_.size() >= required_writers_ || has_all_tokens(); }
	// It has every token, and enough nodes wrote its next number: it has nothing more to say.
	bool is_finished() const { return has_all_tokens() && writers_of_announced_.size() >= required_writers_; }
	bool is_superseded() const { return is_superseded_; }  // a node knows a higher number than the one it says
	uint64_t started_at() const { return started_at_; }

private:
	// When a token was last asked for, and of which node.
	struct AskedToken {
		uint64_t asked_at = 0;  // 0: never
		int32_t node = no_node;
	};

	// ---- what comes
	void receive_token_piece(const Piece &piece);
	void store_token(int32_t step, int32_t token);
	void choose_number(uint32_t lowest_free_number);
	void record_datagram(const Datagram &datagram);
	void answer_ask(int32_t to, const Ask &ask);
	void send_value(int32_t to, const Ask &ask, const std::vector<char> &value);

	// ---- what it says and asks
	void announce_number(uint32_t number);
	void send_due_datagrams();
	void send_reports();
	void ask_for_tokens();
	int32_t choose_token_provider(int32_t step, int32_t last_asked, bool asks_non_holders) const;
	bool holds(int32_t node, const PeerRecord &peer, const ValueName &token) const;
	Datagram start_datagram(int32_t to);
	Datagram start_asking_datagram(int32_t to);
	void send(int32_t to, Datagram &&datagram);

	// the step that yields the first token
	int32_t first_token_step() const { return steps_.prompt_step_count() - 1; }

	NodeNetwork &network_;
	const Graph graph_;
	const Placement placement_;  // the nodes as the layout places them: a requester keeps no roster
	PeerRecords peer_records_;
	Request request_;
	std::vector<char> request_bytes_;
	RequestSteps steps_;
	ReceivedTokens tokens_;
	std::map<int32_t, int32_t> reported_tokens_;  // by node: how many of the request's tokens it last said it has
	int32_t next_step_ = 0;                       // the step of the token it collects next
	std::map<int32_t, int32_t> later_tokens_;     // by step: tokens that came before an earlier one
	std::map<int32_t, AskedToken> asked_tokens_;  // by step
	bool has_started_ = false;
	bool is_superseded_ = false;
	uint64_t now_ = 0;
	uint64_t started_at_ = 0;
	uint32_t highest_used_number_ = 0;        // the highest number used: the one it says, once its request has one
	const size_t required_writers_;           // how many nodes must write what it says
	std::set<int32_t> writers_of_announced_;  // the nodes that last said they did
	std::map<int32_t, uint64_t> told_at_;     // by node: when it was last told what the requester says now
	WillProduce will_produce_ = nullptr;
};

}  // namespace protocol
