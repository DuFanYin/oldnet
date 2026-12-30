#include "protocol/requester/requester.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "protocol/base/formats.h"
#include "protocol/membership/candidate_choice.h"
#include "protocol/transport/pieces.h"

namespace protocol {

Requester::Requester(const Layout &layout, const ModelShape &model, const Settings &settings, NodeNetwork &network,
	int32_t id, std::vector<int32_t> prompt, int n_gen)
	: layout_(layout),
	  config_(make_group_config(settings, model)),
	  timing_(make_timing(settings)),
	  group_id_(make_group_id(layout, config_, timing_)),
	  id_(id),
	  network_(network),
	  graph_(layout, config_),
	  placement_(graph_),
	  peer_records_(timing_, config_.link, layout_.N),
	  required_writers_(static_cast<size_t>(std::min(settings.required_writers, layout_.S)))
{
	request_.id = { .requester = id_, .number = 0 };
	request_.n_gen = n_gen;
	request_.chunk_len = settings.chunk_len;
	request_.prompt = std::move(prompt);
}

void Requester::start(Time now, uint32_t last_used_number)
{
	now_ = now;
	started_at_ = now;
	highest_used_number_ = last_used_number;
	const int prompt_tokens = common::narrow<int>(request_.prompt.size());
	if (!request_fits(prompt_tokens, request_.chunk_len, request_.n_gen, config_.n_ctx))
		return;
	has_started_ = true;
	steps_ = RequestSteps(prompt_tokens, request_.chunk_len, request_.n_gen);
	next_step_ = first_token_step();
	send_due_datagrams();
}

void Requester::tick(Time now)
{
	now_ = std::max(now_, now);
	if (has_started_)
		for (int32_t node : peer_records_.update_due_retries(now_))
			send(node, start_asking_datagram(node));
	send_due_datagrams();
}

void Requester::receive_datagram(Time now, int32_t from, std::vector<char> &&bytes)
{
	now_ = std::max(now_, now);
	if (!has_started_)
		return;
	// A piece does not count as hearing from its sender.
	if (const std::optional<ReceivedPiece> received = decode_piece(bytes, group_id_)) {
		if (layout_.is_node(from))
			receive_token_piece(received->piece);
		return;
	}
	std::optional<Datagram> decoded = decode(bytes, group_id_);
	if (!decoded)
		return;
	Datagram &datagram = *decoded;
	datagram.sender = from;
	peer_records_.clear_foreign_echo(datagram);
	if (!layout_.is_node(from))
		return;
	// Datagrams may come in another order than they were said in. What a node said before a word of it that has
	// come already does not stand.
	if (!peer_records_.is_said_before_latest(datagram))
		record_datagram(datagram);
	peer_records_.record_datagram(datagram, now_);
	for (const Ask &ask : datagram.asks)
		answer_ask(from, ask);
	if (datagram.wants_answer)
		send(from, start_datagram(from));
	send_due_datagrams();
}

// ---- what comes

// A token fits in one piece.
void Requester::receive_token_piece(const Piece &piece)
{
	const bool is_token = piece.name.request == request_.id && piece.name.kind == ValueKind::token;
	const bool is_whole = piece.offset == 0 && piece.total_bytes == piece.bytes.size();
	if (!is_token || !is_whole)
		return;
	const std::optional<int32_t> token = decode_token(piece.bytes);
	if (!token)
		return;
	put_token(piece.name.step, *token);
	send_due_datagrams();
}

void Requester::put_token(int32_t step, int32_t token)
{
	if (step != next_step_ || step >= steps_.step_count() || token == no_token)
		return;
	tokens_.tokens.push_back(token);
	tokens_.arrived_at.push_back(now_);
	next_step_++;
	asked_token_ = {};
	if (has_all_tokens())
		announce_number(request_.id.number + 1);
}

void Requester::choose_number(uint32_t lowest_free_number)
{
	announce_number(std::max(lowest_free_number, highest_used_number_ + 1));
	request_.id.number = highest_used_number_;
	request_bytes_ = encode_request(request_);
}

void Requester::record_datagram(const Datagram &datagram)
{
	const int32_t from = datagram.sender;
	if (!request_.id.number && datagram.lowest_free_request_number)
		choose_number(datagram.lowest_free_request_number);
	for (const RequestReport &report : datagram.request_reports) {
		if (report.request.requester != id_ || !request_.id.number)
			continue;
		reported_tokens_[from] = report.request == request_.id ? std::max(report.held_token_count, 0) : 0;
		// A node reports only what its storage has written. The next number names no request, so there the
		// number is enough.
		const bool has_written = report.request.number == highest_used_number_ &&
			(has_all_tokens() || report.held_token_count > request_not_held);
		if (has_written)
			writers_of_announced_.insert(from);
		else
			writers_of_announced_.erase(from);
		is_superseded_ = is_superseded_ || report.request.number > highest_used_number_;
	}
}

void Requester::answer_ask(int32_t to, const Ask &ask)
{
	if (ask.name.request != request_.id)
		return;
	const int32_t step = ask.name.step;
	const bool is_collected = step >= first_token_step() && step < next_step_;
	if (ask.name.kind == ValueKind::request)
		send_value(to, ask, request_bytes_);
	else if (ask.name.kind == ValueKind::token && is_collected)
		send_value(to, ask, encode_token(tokens_.tokens[static_cast<size_t>(step - first_token_step())]));
}

void Requester::send_value(int32_t to, const Ask &ask, const std::vector<char> &value)
{
	for (const Piece &piece : asked_pieces(ask, value, timing_.window_bytes(config_.link)))
		network_.send(to, encode_piece(piece, id_, group_id_));
}

// ---- what it says and asks

void Requester::announce_number(uint32_t number)
{
	highest_used_number_ = number;
	writers_of_announced_.clear();
	told_at_.clear();
}

void Requester::send_due_datagrams()
{
	if (!has_started_)
		return;
	if (!is_finished())
		send_reports();
	if (!has_all_tokens() && !writers_of_announced_.empty())
		ask_for_next_token();
}

// Tells what the requester says now to as many nodes as still have to write it, each once per refresh interval. When
// none has to, or the request has no number yet, it tells one node. It begins at node id % N, so that requesters begin
// at different nodes. An unresponsive node is passed over until an ask to it is due.
void Requester::send_reports()
{
	const bool needs_writers = request_.id.number && writers_of_announced_.size() < required_writers_;
	size_t nodes_to_tell = needs_writers ? required_writers_ - writers_of_announced_.size() : 1;
	for (int32_t offset = 0; offset < layout_.N && nodes_to_tell > 0; offset++) {
		const int32_t node = static_cast<int32_t>((static_cast<uint32_t>(id_) + static_cast<uint32_t>(offset)) %
			static_cast<uint32_t>(layout_.N));
		const bool is_unresponsive = peer_records_.is_unresponsive(node, now_);
		if (is_unresponsive && !peer_records_.is_ask_due(node, now_))
			continue;
		if (needs_writers && writers_of_announced_.contains(node))
			continue;
		nodes_to_tell--;
		const auto [told, is_first] = told_at_.try_emplace(node, now_);
		// One that was told a retry interval ago and is not heard may be gone: two more are told for it. So the
		// nodes told double with each interval until one answers, however many in a row are gone.
		const bool is_silent = !is_first && now_ - told->second >= timing_.retry_interval(config_.link) &&
			!peer_records_.find_fresh_and_responsive(node, now_);
		if (is_silent)
			nodes_to_tell += 2;
		const bool was_just_told = !is_first && now_ - told->second < timing_.refresh_interval;
		if (was_just_told && !is_unresponsive)
			continue;
		told->second = now_;
		send(node, start_asking_datagram(node));
	}
}

// Asks for the next token alone, and again each retry interval until it comes.
void Requester::ask_for_next_token()
{
	if (asked_token_.asked_at.is_set() && now_ - asked_token_.asked_at < timing_.retry_interval(config_.link))
		return;
	const ValueName token = token_name(request_.id, next_step_);
	const int32_t node = choose_token_provider(token);
	if (node == no_node)
		return;
	asked_token_ = { .asked_at = now_, .node = node };
	Datagram datagram = start_asking_datagram(node);
	datagram.asks.push_back({ .name = token });
	send(node, std::move(datagram));
}

// The node to ask for the next token (no_node: none). First the nodes that say they hold it, in rotation, so that one
// that sends nothing is followed by another. If none does, one that is forecast to produce it (set_producer_forecast),
// or else the candidates in rotation.
int32_t Requester::choose_token_provider(const ValueName &token) const
{
	const int32_t last_asked = asked_token_.node;
	std::vector<int32_t> nodes;
	for (const auto &[endpoint, peer] : peer_records_.records())
		if (layout_.is_node(endpoint) && holds(endpoint, peer, token))
			nodes.push_back(endpoint);
	const int32_t holder = peer_records_.next_candidate(nodes, now_, static_cast<uint32_t>(id_), last_asked);
	if (holder != no_node)
		return holder;

	for (int32_t candidate : placement_.candidate_nodes(graph_.candidates(token)))
		if (candidate != id_ && std::find(nodes.begin(), nodes.end(), candidate) == nodes.end())
			nodes.push_back(candidate);
	CandidateChoice choice(last_asked, no_node);
	for (int32_t node : nodes) {
		const PeerRecord *peer = will_produce_ ? peer_records_.find_fresh_and_responsive(node, now_) : nullptr;
		if (peer && !holds(node, *peer, token) && will_produce_(graph_, node, *peer, token))
			choice.add(node, 1);
	}
	const int32_t producer = choice.choose(static_cast<uint32_t>(id_)).node;
	return producer != no_node ? producer
				   : peer_records_.next_candidate(nodes, now_, static_cast<uint32_t>(id_), last_asked);
}

bool Requester::holds(int32_t node, const PeerRecord &peer, const ValueName &token) const
{
	if (!peer_records_.is_fresh(peer, now_))
		return false;
	const bool computes_this = peer.lane.request == request_.id;
	if (computes_this && graph_.holds(node, peer.node_record, peer.lane.record, token))
		return true;
	const auto found = reported_tokens_.find(node);
	return found != reported_tokens_.end() && token.step - first_token_step() < found->second;
}

Datagram Requester::start_datagram(int32_t to)
{
	Datagram datagram;
	datagram.sender = id_;
	peer_records_.put_echo(datagram, to, now_);
	if (!request_.id.number)
		return datagram;
	datagram.lane.request = request_.id;
	datagram.lane.record.has_request = true;
	datagram.lane.record.first_missing_token_step = next_step_;
	if (has_all_tokens())
		datagram.request_reports.push_back({ .request = { .requester = id_, .number = highest_used_number_ },
			.held_token_count = request_not_held });
	else
		datagram.request_reports.push_back(
			{ .request = request_.id, .held_token_count = tokens_.tokens.size() });
	return datagram;
}

Datagram Requester::start_asking_datagram(int32_t to)
{
	Datagram datagram = start_datagram(to);
	datagram.wants_answer = true;
	return datagram;
}

void Requester::send(int32_t to, Datagram &&datagram)
{
	// A node keeps the later of two datagrams with one echo, so two sent at one time need different stamps.
	datagram.stamp = peer_records_.take_stamp(now_);
	if (datagram.wants_answer)
		peer_records_.record_ask(to, datagram.stamp.time);
	network_.send(to, encode(datagram, group_id_));
}

}  // namespace protocol
