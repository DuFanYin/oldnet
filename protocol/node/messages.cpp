// What a node hears and says. Each field of an arriving datagram goes to the unit that keeps it. Every datagram the
// node sends gets its header and its stamp here.
#include "protocol/node/node.h"

#include <algorithm>
#include <optional>

namespace protocol {

// ---- what it hears

void Node::receive_datagram(int32_t sender, std::vector<char> &&bytes)
{
	if (sender == env.id || !(env.layout.is_node(sender) || env.layout.is_requester(sender)))
		return;
	// A piece comes from a node, or from a requester (the request itself, a token). It says nothing about its
	// sender, so it does not count as hearing from it. The node reconciles only if Fetcher::take_piece says so.
	if (const std::optional<ReceivedPiece> received = decode_piece(bytes, env.group_id)) {
		const Piece &piece = received->piece;
		if (!env.graph.is_valid_name(piece.name))
			return;
		counts_.datagrams_in++;
		counts_.pieces_in++;
		// A piece has no stamp: it counts as sent in the incarnation its sender was last heard in.
		const Fetcher::PieceResult result =
			fetcher_.take_piece(piece, sender, membership_.peer_records().last_incarnation(sender), now_);
		counts_.pieces_unused += !result.is_used;
		if (result.needs_reconcile)
			reconcile();
		return;
	}
	std::optional<Datagram> decoded = decode(bytes, env.group_id);
	if (!decoded)
		return;
	Datagram &datagram = *decoded;
	// No node of the group names a value or a shard outside the layout, so such a datagram is dropped. This also
	// keeps what is stored per node within its bound (Roster::max_memory_bytes).
	if (!has_valid_names_and_shards(env.layout, env.graph, datagram))
		return;
	datagram.sender = sender;
	counts_.datagrams_in++;
	// In this order: clear_foreign_echo() clears the very echo that shows the storage was wiped.
	if (membership_.raise_incarnation_past_echo(datagram))
		storage_.raise_incarnation(membership_.peer_records().incarnation().number);
	membership_.peer_records().clear_foreign_echo(datagram);
	const bool owes_datagram = handle_datagram(std::move(datagram));
	reconcile();
	// The two rosters differ, and the sender has been sent nothing since. It gets a datagram with this node's
	// digest and the entries it lacks.
	if (owes_datagram && membership_.roster().still_owes_datagram(sender))
		send_datagram(sender, start_datagram(sender, max_datagram_bytes));
}

bool Node::handle_datagram(Datagram &&datagram)
{
	const bool is_node = env.layout.is_node(datagram.sender);
	// A requester reports only on its own requests.
	if (!is_node)
		std::erase_if(datagram.request_reports,
			[&](const RequestReport &report) { return report.request.requester != datagram.sender; });
	if (is_node)
		request_reporter_.record_node_heard();
	// This comes before merge_reports: what the sender says of the requests counts by whether it is alive, and this
	// very datagram may show that.
	const RequestId computed_before = request_computed_by(datagram.sender);
	const bool is_latest_word = !membership_.peer_records().is_said_before_latest(datagram);
	const bool owes_datagram = membership_.record_datagram(datagram, now_);
	// It computes another request now: its asks for the steps of the one before are dropped.
	if (computed_before && request_computed_by(datagram.sender) != computed_before)
		provider_.drop_step_asks(datagram.sender, computed_before);
	request_headers_.merge_reports(datagram.sender, datagram.request_reports, datagram.lowest_free_request_number,
		is_latest_word, [this](int32_t node) { return is_alive(node); });
	update_request();
	if (is_latest_word)
		for (const RequestReport &report : datagram.request_reports)
			fetcher_.record_report(datagram.sender, report);
	if (membership_.raise_incarnation_past_roster())
		storage_.raise_incarnation(membership_.peer_records().incarnation().number);
	fetcher_.record_answers(datagram);
	if (membership_.peer_records().is_superseded(datagram))
		datagram.asks.clear();
	if (datagram.wants_answer || !datagram.asks.empty())
		answer_asks(datagram);
	if (is_node && membership_.finish_gossip(datagram))
		send_liveness_ages(datagram.sender);
	// The node decides at once whether to move, not at its next gossip interval. It does so for no other datagram,
	// because the matching looks at every node.
	if (is_awaited_word(datagram))
		move_if_needed();
	return owes_datagram;
}

// The word that the node waits for to leave its shard: a node with a lower id says, since the match, that it is on the
// shard.
bool Node::is_awaited_word(const Datagram &datagram) const
{
	const bool is_lower_node = env.layout.is_node(datagram.sender) && datagram.sender < env.id;
	if (!is_lower_node || vacancy_match_.matched_shard == no_shard)
		return false;
	const PeerRecord *peer =
		membership_.peer_records().find_answer_after(datagram.sender, vacancy_match_.matched_at_stamp);
	return peer && peer->node_record.shard == hosted_shard_.current_shard();
}

const PeerRecord *Node::find_record(int32_t node) const
{
	if (!env.layout.is_node(node))
		return nullptr;
	return membership_.peer_records().find_record(node);
}

RequestId Node::request_computed_by(int32_t node) const
{
	const PeerRecord *peer = find_record(node);
	return peer ? peer->lane.request : RequestId{};
}

// ---- what it says

std::optional<OtherStageLog> Node::find_log_of_stage_of(int32_t endpoint) const
{
	const PeerRecord *peer = find_record(endpoint);
	const RequestRun *run = lane_.run();
	const bool may_lack_it = peer && peer->node_record.shard != no_shard && run && run->loaded_request() &&
		peer->lane.request == run->request();
	if (!may_lack_it)
		return std::nullopt;
	const int32_t stage = env.layout.stage(peer->node_record.shard);
	if (run->is_on_shard() && run->stage() == stage)
		return std::nullopt;
	const int32_t through = run->other_stage_logged_through(stage);
	return through != before_first_step ? std::optional(OtherStageLog{ .stage = stage, .through = through })
					    : std::nullopt;
}

Datagram Node::start_datagram(int32_t endpoint, size_t max_bytes)
{
	Datagram datagram;
	datagram.sender = env.id;
	membership_.peer_records().put_echo(datagram, endpoint, now_);
	datagram.node_record = node_record_;
	datagram.lane = NamedLaneRecord{ .request = lane_.request(),
		.record = lane_.record(),
		.receiver_stage_log = find_log_of_stage_of(endpoint) };
	add_request_reports(endpoint, datagram);
	datagram.roster_digest = membership_.roster().digest();
	const size_t size = datagram_bytes(datagram);
	datagram.roster_entries = membership_.entries_to_send(endpoint, max_bytes > size ? max_bytes - size : 0, now_);
	return datagram;
}

uint64_t Node::count_optimization_fields(const Datagram &datagram) const
{
	uint64_t words = datagram.kept_ask_refresh.has_value() + datagram.kept_ask_refresh_answer.has_value();
	for (const Ask &ask : datagram.asks) {
		words += ask.is_for_lost_bytes;
		words += ask.only_if_held && !fetcher_.is_fetched_with_slot(ask.name);
	}
	for (const Answer &answer : datagram.answers)
		words += answer.is_ask_kept;
	return words;
}

Time Node::send_datagram(int32_t endpoint, Datagram &&datagram)
{
	const Time stamp = membership_.stamp_and_record(endpoint, datagram, now_);
	// An ask that says its bytes were lost may be of either optimization, so it is not counted among the kept
	// asks'.
	const uint64_t words = count_optimization_fields(datagram);
	const auto lost_count = std::count_if(
		datagram.asks.begin(), datagram.asks.end(), [](const Ask &ask) { return ask.is_for_lost_bytes; });
	counts_.optimization_words += words;
	counts_.kept_ask_words += words - static_cast<uint64_t>(lost_count);
	send_bytes(endpoint, encode(datagram, env.group_id));
	return stamp;
}

void Node::send_piece(int32_t endpoint, const Piece &piece)
{
	const bool is_parity = piece.parity_count != 0;
	counts_.optimization_words += is_parity;
	counts_.parity_words += is_parity;
	send_bytes(endpoint, encode_piece(piece, env.id, env.group_id));
}

void Node::send_bytes(int32_t endpoint, std::vector<char> &&bytes)
{
	counts_.datagrams_out++;
	counts_.bytes_out += bytes.size();
	uplink_.occupy_link(bytes.size(), now_);
	network_.send(endpoint, std::move(bytes));
}

void Node::add_request_reports(int32_t endpoint, Datagram &datagram)
{
	std::optional<RequestReporter::PeerRequests> peer_requests;
	if (const PeerRecord *peer = find_record(endpoint))
		peer_requests = { .computing_requester = peer->lane.request.requester,
			.last_reported_requester = peer->last_reported_requester };
	RequestReporter::Reports reports =
		request_reporter_.make_reports(endpoint, peer_requests, lane_.request().requester, request_headers_);
	datagram.request_reports = std::move(reports.request_reports);
	datagram.lowest_free_request_number = reports.lowest_free_request_number;
}

void Node::update_own_entry()
{
	const OwnEntryKey key{
		.incarnation = membership_.peer_records().incarnation(),
		.shard = hosted_shard_.current_shard(),
		.storage_version = hosted_shard_.storage_version(),
		.logs_version = logs_.version(),
	};
	const bool is_same_key = own_entry_key_.matches(key);
	if (is_same_key && !verifier_.is_on())
		return;
	const bool has_changed = membership_.update_own_entry(hosted_shard_.current_shard(),
		hosted_shard_.storage_diff(),
		shards_with_logged_values(env.layout, env.config, env.id, hosted_shard_.current_shard(), logs_));
	verifier_.check([&] { return !(has_changed && is_same_key); },
		"its roster entry changed, though nothing it is computed from did");
	own_entry_key_.set(key);
}

void Node::send_probe(int32_t node)
{
	// A requester's address is known only once it has sent something.
	if (node == env.id || (!env.layout.is_node(node) && !membership_.peer_records().has_heard_from(node)))
		return;
	Datagram datagram = start_datagram(node, max_datagram_bytes);
	datagram.wants_answer = true;
	send_datagram(node, std::move(datagram));
}

void Node::start_gossip(bool is_new_interval)
{
	const int32_t node = membership_.take_gossip_partner(now_, is_new_interval);
	if (node == no_node)
		return;
	Datagram datagram = start_datagram(node, max_datagram_bytes);
	datagram.wants_answer = true;
	datagram.starts_gossip = true;
	membership_.record_gossip_ask(send_datagram(node, std::move(datagram)));
}

void Node::send_liveness_ages(int32_t node)
{
	for (size_t first_node = 0; first_node < static_cast<size_t>(env.layout.N); first_node += max_age_nodes) {
		Datagram datagram = start_datagram(node, max_header_bytes);
		datagram.first_age_node = common::narrow<uint16_t>(first_node);
		datagram.liveness_ages =
			membership_.liveness().make_liveness_ages(common::narrow<int32_t>(first_node), env.id, now_);
		send_datagram(node, std::move(datagram));
	}
}

// ---- what it asks of others (protocol/exchange/fetcher.h)

void Node::send_asks(OutgoingAsks &&asks)
{
	pack_asks(std::move(asks), [&](int32_t endpoint) { return start_datagram(endpoint, max_header_bytes); },
		[&](int32_t endpoint, Datagram &&datagram) { send_datagram(endpoint, std::move(datagram)); });
}

// ---- what others ask of it (protocol/exchange/provider.h)

void Node::answer_asks(const Datagram &datagram)
{
	// A datagram that starts a gossip has no asks.
	if (datagram.starts_gossip && env.layout.is_node(datagram.sender)) {
		send_liveness_ages(datagram.sender);
		return;
	}
	Provider::AnswerResult result = provider_.answer_asks(datagram, node_record_, now_);
	if (!datagram.wants_answer)
		return;
	// The answers take fewer bytes than the asks did, so there is room for a header.
	const size_t size = answers_bytes(result.answers.size()) + (result.refresh_answer ? refresh_answer_bytes : 0);
	Datagram answer = start_datagram(datagram.sender, max_datagram_bytes - size);
	// The header may still take more than it was given: then the last answers are left out.
	add_answers(answer, std::move(result.answers), result.refresh_answer);
	send_datagram(datagram.sender, std::move(answer));
}

void Node::tell_value_will_not_come(const std::set<int32_t> &askers)
{
	for (int32_t node : askers)
		send_datagram(node, start_datagram(node, max_datagram_bytes));
}

void Node::use_free_uplink()
{
	uplink_.send_ready_pieces(now_, [&](int32_t endpoint) { return membership_.is_unreachable(endpoint, now_); },
		[&](int32_t endpoint, const Piece &piece) { send_piece(endpoint, piece); });
	// What left makes room for the next reads for others.
	local_values_.start_reads(now_);
}

}  // namespace protocol
