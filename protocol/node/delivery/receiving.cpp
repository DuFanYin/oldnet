// What a request's values are getting here (receiving.h).
#include "protocol/node/delivery/receiving.h"

#include <algorithm>
#include <iterator>

namespace protocol {

// ---- what comes in pieces

Receiving::PieceCame Receiving::piece(const ValueName &n, Msg &m, const ReturnPath &from, uint64_t now, const Link &link)
{
	const bool bulk = ValueRoles::bulk(n);
	auto [it, fresh] = incoming_.try_emplace(n);
	adds += fresh;
	IncomingValue *k = &it->second;
	if (bulk && !k->from.empty() && !k->came_from(m.h.src))
		return { PieceCame::Outcome::other_copy };
	if (bulk && !k->asked.rounds)	// its first: the burst its giver sends unasked
		k->burst((int)(m.h.part >> 16), link.burst_pieces(), now);
	if (bulk)	// the rest is asked the way it comes
		k->asked.via = from.via;
	const int passed = k->passed();
	auto newly_missing = [&] {
		if ((m.h.part & 0xffff) == parity_index && k->n_missing())
			return true;
		for (int i = std::max(passed, 0), p = k->passed(); i < p; i++)
			if (!k->has(i))
				return true;
		return false;
	};
	// In flight: what its first piece said of when all of it will have left its sender's link up (in turn)
	auto said_until = [&] {
		if (const int64_t ms = value_header(m.h).in_turn_ms; ms >= 0)
			k->until = std::max(k->until, now + (uint64_t)ms * 1000000);
	};
	switch (k->add(now, m.h.src, m, (size_t)link.piece_max())) {
	case IncomingValue::PieceOutcome::wrong:
		if (fresh)
			drop_incoming(n);
		return { PieceCame::Outcome::wrong };
	case IncomingValue::PieceOutcome::again:
		said_until();
		return { PieceCame::Outcome::again, !bulk && newly_missing() };
	case IncomingValue::PieceOutcome::added: {
		said_until();
		if (bulk)
			return { PieceCame::Outcome::added, false, k->came((int)(m.h.part & 0xffff), now) };
		return { PieceCame::Outcome::added, newly_missing() };
	}
	case IncomingValue::PieceOutcome::whole:
		break;
	}
	m.data = k->whole();
	m.h.part = 0;
	drop_incoming(n);
	return { PieceCame::Outcome::whole };
}

void Receiving::expect(const ValueName &n, int pieces, int src, uint64_t now)
{
	auto [it, fresh] = incoming_.try_emplace(n);
	adds += fresh;
	IncomingValue &k = it->second;
	k = IncomingValue{};
	k.burst(pieces, 0, now);
	k.from = { { src, -1 } };
}

void Receiving::source_told(const ValueName &n, int src, uint64_t t)
{
	if (auto it = incoming_.find(n); it != incoming_.end() && !it->second.from.empty() && it->second.from.begin()->first == src)
		it->second.asked.told = std::max(it->second.asked.told, t);
}

// ---- as the core lets values go

void Receiving::drop_values()
{
	std::erase_if(incoming_, [](const auto &e) { return e.first.kind != v_checkpoint; });
}

void Receiving::drop_behind(int32_t done, const ValueRoles &r)
{
	const Looked now{ done, r.shard(), adds };
	if (behind_looked == now)	// nothing goes that did not go when it last looked
		return;
	behind_looked = now;
	std::erase_if(incoming_, [&](const auto &e) { return e.first.kind != v_checkpoint && r.behind_kv_cache(e.first, done); });
}

void Receiving::drop_head_inputs(int32_t last_stage_progress, const ValueRoles &r)
{
	const Looked now{ last_stage_progress, r.shard(), adds };
	if (head_looked == now)
		return;
	head_looked = now;
	std::erase_if(incoming_, [&](const auto &e) { return r.head_input(e.first) && r.head_past(e.first, last_stage_progress); });
}

void Receiving::drop_checkpoints(const CheckpointRetention &kept)
{
	std::erase_if(incoming_, [&](const auto &e) { return e.first.kind == v_checkpoint && !kept.retains(e.first.step); });
}

void Receiving::allreduce_done(int32_t step, uint32_t allreduce)
{
	std::erase_if(incoming_, [&](const auto &e) {
		return ValueRoles::of_allreduce(e.first) && e.first.allreduce == allreduce && e.first.step == step;
	});
}

// ---- how the wait pulls each value

bool Receiving::answers_ask(const ValueName &grp, int x, const ValueRoles &r) const
{
	if (asked_of(grp) == x)
		return true;
	return std::any_of(pulls.begin(), pulls.end(), [&](const auto &p) { return p.second.node == x && r.group(p.first) == grp; });
}

bool Receiving::last_pull_over(const ValueName &t, int missing, bool came_from_it)
{
	PiecePull &f = pulls.at(t);
	if (missing >= f.missing) {
		const bool same = missing == INT32_MAX && !f.again;
		if (!same)
			f.tried.insert(f.node);
		return same;
	}
	f.round = false;
	return came_from_it;
}

void Receiving::round_done(const ValueName &t)
{
	PiecePull &f = pulls[t];
	f.tried.clear();
	f.node = -1;
	f.again = false;
	f.round = true;
}

void Receiving::pulling_from(const ValueName &t, int x, bool again, int missing, uint64_t now)
{
	PiecePull &f = pulls[t];
	f.again = again;
	f.node = x;
	f.t = now;
	f.missing = missing;
}

void Receiving::wait_changed(uint64_t now, const Settings &set)
{
	asked_of_.clear();
	std::erase_if(pulls, [&](const auto &p) { return !incoming_.count(p.first); });	// pulled, still coming: its pull stays
	std::erase_if(last_in_, [&](const auto &l) { return now - l.second >= ms_ns(set.missing_timeout_ms); });
}

}	// namespace protocol
