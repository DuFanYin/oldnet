#include "protocol/exchange/catch_up.h"

#include <algorithm>
#include <optional>

namespace protocol {

CatchUp::CatchUp(const Env &env, const PeerRecords &peer_records, const Placement &placement,
	const HostedShard &hosted_shard, const Holders &holders)
	: env_(env),
	  peer_records_(peer_records),
	  placement_(placement),
	  hosted_shard_(hosted_shard),
	  holders_(holders)
{
}

void CatchUp::switch_request(const RequestId *request)
{
	request_id_ = request ? *request : RequestId{};
	is_holding_up_ = false;
	others_on_shard_ = {};
	log_search_ = {};
}

std::vector<int32_t> CatchUp::update(int32_t kv_cache_step, int32_t own_log_step, int32_t last_token_step, Time now)
{
	update_is_holding_up(kv_cache_step, last_token_step, now);
	std::vector<int32_t> nodes = nodes_to_ask_how_far(now);
	nodes.append_range(nodes_to_ask_for_log(own_log_step, last_token_step, now));
	return nodes;
}

void CatchUp::update_is_holding_up(int32_t kv_cache_step, int32_t last_token_step, Time now)
{
	OthersOnShard &others = others_on_shard_;
	const int32_t shard = hosted_shard_.current_shard(), log_step = holders_.max_stage_log_step();
	if (shard != others.shard || log_step > others.log_step) {
		others.shard = shard;
		others.log_step = log_step;
		others.since_stamp = peer_records_.last_stamp();
	}
	const int32_t made = std::max(kv_cache_step, before_first_step);  // no KV cache yet: no step made either
	others.silent.clear();
	others.have_all_said = false;
	if (shard != no_shard && std::max(log_step, last_token_step) > made + 1)
		hear_others_on_shard(now);
	is_holding_up_ = log_step > made + 1 && is_none_past(made);
}

void CatchUp::hear_others_on_shard(Time now)
{
	OthersOnShard &others = others_on_shard_;
	others.farthest_kv_cache_step = no_step;
	const Candidates candidates = env_.graph.snapshot_taker_candidates(others.shard);
	std::optional<uint64_t> key = placement_.next_key_from(candidates, 0);
	for (int looked_at = 0; key && looked_at < Holders::max_candidates_looked_at; looked_at++) {
		const int32_t node = Placement::node_of_key(*key);
		key = placement_.next_key_from(candidates, *key + 1);
		if (!holders_.has_address(node) || placement_.is_failed(node))
			continue;
		const PeerRecord *peer = peer_records_.find_fresh_and_responsive(node, now);
		if (!peer || !peer_records_.find_answer_after(node, others.since_stamp))
			others.silent.push_back(node);
		else if (peer->lane.request == request_id_ && peer->node_record.shard == others.shard)
			others.farthest_kv_cache_step =
				std::max(others.farthest_kv_cache_step, peer->lane.record.kv_cache_step);
	}
	others.have_all_said = !key && others.silent.empty();
}

std::vector<int32_t> CatchUp::nodes_to_ask_how_far(Time now) const
{
	std::vector<int32_t> nodes = others_on_shard_.silent;
	std::erase_if(nodes,
		[&](int32_t node) { return !peer_records_.is_ask_due_since(node, others_on_shard_.since_stamp, now); });
	return nodes;
}

std::vector<int32_t> CatchUp::nodes_to_ask_for_log(int32_t own_log_step, int32_t last_token_step, Time now)
{
	const int32_t shard = hosted_shard_.current_shard(), stage = holders_.own_stage();
	if (shard != log_search_.shard)
		log_search_ = { .shard = shard, .since_stamp = peer_records_.last_stamp() };
	const int32_t wanted_step = last_token_step - 1;
	std::vector<int32_t> nodes;
	if (shard == no_shard || own_log_step >= wanted_step || holders_.has_enough_log_holders(wanted_step))
		return nodes;
	for (int looked_at = 0; looked_at < Holders::max_candidates_looked_at; looked_at++) {
		const Candidates candidates = log_search_.is_among_storing ? env_.graph.snapshot_candidates(shard)
									   : env_.graph.stage_log_candidates(stage);
		const std::optional<int32_t> node = placement_.advance_cursor(candidates, log_search_.cursor,
			placement_.start_key_for(candidates, holders_.place_in_stage(), 0));
		if (node && is_to_ask_for_log(*node, now))
			nodes.push_back(*node);
		if (node)
			continue;
		log_search_.cursor = {};
		log_search_.is_among_storing =
			!log_search_.is_among_storing && env_.config.last_snapshot_step(last_token_step) > own_log_step;
		if (!log_search_.is_among_storing)
			break;
	}
	std::ranges::sort(nodes);
	const auto repeated = std::ranges::unique(nodes);
	nodes.erase(repeated.begin(), repeated.end());
	return nodes;
}

bool CatchUp::is_to_ask_for_log(int32_t node, Time now) const
{
	if (!holders_.has_address(node) || placement_.is_failed(node) ||
		placement_.is_on_stage(node, holders_.own_stage()))
		return false;
	const Time since = log_search_.since_stamp;
	if (const PeerRecord *peer = peer_records_.find_answer_after(node, since)) {
		const bool has_said_it_has_none = peer->lane.request == request_id_ && !holders_.find_other_log(*peer);
		if (peer_records_.is_fresh(*peer, now) || has_said_it_has_none)
			return false;
	}
	return peer_records_.is_ask_due_since(node, since, now);
}

}  // namespace protocol
