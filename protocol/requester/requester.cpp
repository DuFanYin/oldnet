#include "protocol/requester/requester.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "protocol/base/formats.h"
#include "protocol/membership/candidate_choice.h"
#include "protocol/transport/pieces.h"

namespace protocol {

Requester::Requester(const Layout &layout, const ModelShape &model, const Settings &settings, NodeNetwork &network,
	int id, std::vector<int32_t> prompt, int n_gen)
	: layout(layout),
	  config(make_group_config(settings, model)),
	  timing(make_timing(settings)),
	  group_id(make_group_id(layout, config, timing)),
	  id(id),
	  request_id(request_.id),
	  network_(network),
	  graph_(layout, config),
	  placement_(graph_),
	  peer_records_(timing, config.link, layout.N),
	  required_writers_((size_t)std::min(settings.required_writers, layout.S))
{
	request_.id = { .requester = id, .number = 0 };
	request_.n_gen = n_gen;
	request_.chunk_len = settings.chunk_len;
	request_.prompt = std::move(prompt);
}

void Requester::start(uint64_t now, uint32_t last_used_number)
{
	now_ = now;
	started_at_ = now;
	highest_used_number_ = last_used_number;
	const int prompt_tokens = (int)request_.prompt.size();
	if (!request_fits(prompt_tokens, request_.chunk_len, request_.n_gen, config.n_ctx))
		return;
	has_started_ = true;
	steps_ = RequestSteps(prompt_tokens, request_.chunk_len, request_.n_gen);
	next_step_ = first_token_step();
	send_due_datagrams();
}

void Requester::tick(uint64_t now)
{
	now_ = std::max(now_, now);
	if (has_started_)
		for (int32_t node : peer_records_.due_retries(now_))
			send(node, start_asking_datagram(node));
	send_due_datagrams();
}

void Requester::receive_datagram(uint64_t now, int from, std::vector<char> &&bytes)
{
	now_ = std::max(now_, now);
	if (!has_started_)
		return;
	// A piece carries a value and nothing else; only a token is expected. It does not count as hearing from its
	// sender.
	if (const std::optional<ReceivedPiece> received = decode_piece(bytes, group_id)) {
		if (layout.is_node(from))
			receive_token_piece(received->piece);
		return;
	}
	std::optional<Datagram> decoded = decode(bytes, group_id);
	if (!decoded)
		return;
	Datagram &datagram = *decoded;
	datagram.sender = from;
	peer_records_.clear_foreign_echo(datagram);
	if (!layout.is_node(from))
		return;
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
	const bool is_token = piece.name.request == request_id && piece.name.kind == ValueKind::token;
	const bool is_whole = piece.offset == 0 && piece.total_bytes == piece.bytes.size();
	if (!is_token || !is_whole)
		return;
	const std::optional<int32_t> token = decode_token(piece.bytes);
	if (!token)
		return;
	store_token(piece.name.step, *token);
	send_due_datagrams();
}

void Requester::store_token(int32_t step, int32_t token)
{
	if (step < next_step_ || step >= steps_.step_count() || token == no_token)
		return;
	later_tokens_[step] = token;
	for (auto next = later_tokens_.find(next_step_); next != later_tokens_.end();
		next = later_tokens_.find(next_step_)) {
		tokens_.tokens.push_back(next->second);
		tokens_.arrived_at.push_back(now_);
		later_tokens_.erase(next);
		next_step_++;
	}
	asked_tokens_.erase(asked_tokens_.begin(), asked_tokens_.lower_bound(next_step_));
	if (has_all_tokens())
		announce_number(request_id.number + 1);
}

// Gives the request its number: one above every number that the node knows of or that this requester has used.
void Requester::choose_number(uint32_t lowest_free_number)
{
	announce_number(std::max(lowest_free_number, highest_used_number_ + 1));
	request_.id.number = highest_used_number_;
	request_bytes_ = encode_request(request_);
}

// Reads the highest request number the node knows, which gives this request its number. Then what the node wrote of
// this requester: this request with so many tokens, or a higher number.
void Requester::record_datagram(const Datagram &datagram)
{
	const int32_t from = datagram.sender;
	if (!request_.id.number && datagram.lowest_free_request_number)
		choose_number(datagram.lowest_free_request_number);
	for (const RequestReport &report : datagram.request_reports) {
		if (report.request.requester != id || !request_.id.number)
			continue;
		reported_tokens_[from] = report.request == request_.id ? std::max(report.held_token_count, 0) : 0;
		const bool has_written = report.request.number == highest_used_number_ &&
			(has_all_tokens() || report.held_token_count > request_not_held);
		if (has_written)
			writers_of_announced_.insert(from);
		else
			writers_of_announced_.erase(from);
		is_superseded_ = is_superseded_ || report.request.number > highest_used_number_;
	}
}

// A node may ask for the request, and for the tokens collected so far.
void Requester::answer_ask(int32_t to, const Ask &ask)
{
	if (ask.name.request != request_id)
		return;
	const int32_t step = ask.name.step;
	const bool is_collected = step >= first_token_step() && step < next_step_;
	if (ask.name.kind == ValueKind::request)
		send_value(to, ask, request_bytes_);
	else if (ask.name.kind == ValueKind::token && is_collected)
		send_value(to, ask, encode_token(tokens_.tokens[(size_t)(step - first_token_step())]));
}

void Requester::send_value(int32_t to, const Ask &ask, const std::vector<char> &value)
{
	for (const Piece &piece : asked_pieces(ask, value, timing.window_bytes(peer_records_.link_to(to))))
		network_.send(to, encode_piece(piece, id, group_id));
}

// ---- what it says and asks

// Changes the number it says: to the request's, or to the one after it once every token has come. So far no node has
// been told the new number or wrote it.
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
		ask_for_tokens();
}

// Tells nodes what the requester says now, each once per refresh interval. It goes through the nodes from its own id
// on, so that requesters begin at different nodes, and skips an unresponsive node until an ask to it is due. It speaks
// to as many nodes as still have to write what it says. Once enough have, or while the request has no number, it speaks
// to one node only.
void Requester::send_reports()
{
	const bool needs_writers = request_.id.number && writers_of_announced_.size() < required_writers_;
	size_t nodes_to_tell = needs_writers ? required_writers_ - writers_of_announced_.size() : 1;
	for (int32_t offset = 0; offset < layout.N && nodes_to_tell > 0; offset++) {
		const int32_t node = (int32_t)(((uint32_t)id + (uint32_t)offset) % (uint32_t)layout.N);
		const bool is_unresponsive = peer_records_.is_unresponsive(node, now_);
		if (is_unresponsive && !peer_records_.is_ask_due(node, now_))
			continue;
		if (needs_writers && writers_of_announced_.contains(node))
			continue;
		nodes_to_tell--;
		const auto [told, is_first] = told_at_.try_emplace(node, now_);
		const bool was_just_told = !is_first && now_ - told->second < timing.refresh_interval;
		if (was_just_told && !is_unresponsive)
			continue;
		told->second = now_;
		send(node, start_asking_datagram(node));
	}
}

// Asks for the next token: a node that holds it, else one that may come to have it. The tokens_asked_ahead tokens after
// it are asked only of nodes that hold them.
void Requester::ask_for_tokens()
{
	constexpr int32_t tokens_asked_ahead = 3;
	const int32_t end_step = std::min(next_step_ + 1 + tokens_asked_ahead, steps_.step_count());
	std::map<int32_t, Datagram> datagrams;  // by node
	for (int32_t step = next_step_; step < end_step; step++) {
		if (later_tokens_.contains(step))
			continue;
		AskedToken &asked = asked_tokens_[step];
		if (asked.asked_at != 0 && now_ - asked.asked_at < timing.retry_interval(config.link))
			continue;
		asked.asked_at = now_;
		const bool is_next = step == next_step_;
		const int32_t node = choose_token_provider(step, asked.node, is_next);
		if (node == no_node)
			continue;
		asked.node = node;
		const auto [datagram, is_new] = datagrams.try_emplace(node);
		if (is_new)
			datagram->second = start_asking_datagram(node);
		datagram->second.asks.push_back({ .name = token_name(request_id, step) });
	}
	for (auto &[node, datagram] : datagrams)
		send(node, std::move(datagram));
}

// The node to ask for this step's token (no_node: none). last_asked: the node asked last time. First the nodes that say
// they hold the token, in rotation, so that one that sends nothing is followed by another. If none does and
// `asks_non_holders` is set: a node that will make the token and keep the ask (set_producer_forecast), else all
// candidates in rotation.
int32_t Requester::choose_token_provider(int32_t step, int32_t last_asked, bool asks_non_holders) const
{
	const ValueName token = token_name(request_id, step);
	std::vector<int32_t> nodes;
	for (const auto &[endpoint, peer] : peer_records_.records_by_node)
		if (layout.is_node(endpoint) && holds(endpoint, peer, token))
			nodes.push_back(endpoint);
	const int32_t holder = peer_records_.next_candidate(nodes, now_, (uint32_t)id, last_asked);
	if (holder != no_node || !asks_non_holders)
		return holder;

	for (int32_t candidate : placement_.candidate_nodes(graph_.candidates(token)))
		if (candidate != id && std::find(nodes.begin(), nodes.end(), candidate) == nodes.end())
			nodes.push_back(candidate);
	CandidateChoice choice(last_asked, no_node);
	for (int32_t node : nodes) {
		const PeerRecord *peer = will_produce_ ? peer_records_.find_fresh_and_responsive(node, now_) : nullptr;
		if (peer && !holds(node, *peer, token) && will_produce_(graph_, node, *peer, token))
			choice.add(node, 1);
	}
	const int32_t producer = choice.choose((uint32_t)id).node;
	return producer != no_node ? producer : peer_records_.next_candidate(nodes, now_, (uint32_t)id, last_asked);
}

// Whether a node holds a token: by its lane record if it computes this request, or by how many tokens it last reported.
bool Requester::holds(int32_t node, const PeerRecord &peer, const ValueName &token) const
{
	if (!peer_records_.is_fresh(peer, now_))
		return false;
	const bool computes_this = peer.lane.request == request_id;
	if (computes_this && graph_.holds(node, peer.node_record, peer.lane.record, token))
		return true;
	const auto found = reported_tokens_.find(node);
	return found != reported_tokens_.end() && token.step - first_token_step() < found->second;
}

Datagram Requester::start_datagram(int32_t to)
{
	Datagram datagram;
	datagram.sender = id;
	datagram.echo = peer_records_.echo_to(to);
	if (!request_.id.number)
		return datagram;
	datagram.lane.request = request_.id;
	datagram.lane.record.has_request = true;
	datagram.lane.record.first_missing_token_step = next_step_;
	if (has_all_tokens())
		datagram.request_reports.push_back({ .request = { .requester = id, .number = highest_used_number_ },
			.held_token_count = request_not_held });
	else
		datagram.request_reports.push_back(
			{ .request = request_.id, .held_token_count = (int32_t)tokens_.tokens.size() });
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
	network_.send(to, encode(datagram, group_id));
}

}  // namespace protocol
