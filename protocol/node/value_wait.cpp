// What a request lacks at this node, and how it is getting it (value_wait.h).
#include "protocol/node/value_wait.h"

#include <algorithm>

namespace protocol {

// ---- IncomingValues

IncomingValues::PieceCame IncomingValues::piece(const ValueName &n, Msg &m, const ReturnPath &from, uint64_t now,
						const Link &link)
{
	const bool bulk = ValueRoles::bulk(n);
	auto [k, fresh] = coming.try_emplace(n);
	if (bulk && !k->second.from.empty() && !k->second.from.count(m.h.src))
		return { PieceCame::OTHER_COPY };
	if (bulk && !k->second.asked.rounds)	// its first: the burst its giver sends unasked
		k->second.burst((int)(m.h.part >> 16), link.burst_pieces(), now);
	if (bulk)	// the rest is asked the way it comes
		k->second.asked.via = from.via;
	const int passed = k->second.passed();
	auto newly_lost = [&] {
		if ((m.h.part & 0xffff) == PARITY && k->second.lost())
			return true;
		for (int i = std::max(passed, 0), p = k->second.passed(); i < p; i++)
			if (k->second.got[i].empty())
				return true;
		return false;
	};
	// On its way: what its first piece said of when all of it will have left its sender's link up (in turn)
	auto said_until = [&] {
		if (const int32_t ms = in_turn_ms(m.h); ms >= 0)
			k->second.until = std::max(k->second.until, now + (uint64_t)ms * 1000000);
	};
	switch (k->second.add(now, m.h.src, m, (size_t)link.datagram_max)) {
	case IncomingValue::WRONG:
		if (fresh)
			coming.erase(k);
		return { PieceCame::WRONG };
	case IncomingValue::AGAIN:
		said_until();
		return { PieceCame::AGAIN, !bulk && newly_lost() };
	case IncomingValue::NEW: {
		said_until();
		if (bulk)
			return { PieceCame::NEW, false, k->second.came((int)(m.h.part & 0xffff), now) };
		return { PieceCame::NEW, newly_lost() };
	}
	case IncomingValue::WHOLE:
		break;
	}
	m.data = k->second.whole();
	m.h.part = 0;
	coming.erase(k);
	return { PieceCame::WHOLE };
}

void IncomingValues::giver_told(const ValueName &n, int src, uint64_t t)
{
	if (auto k = coming.find(n); k != coming.end() && !k->second.from.empty() && k->second.from.begin()->first == src)
		k->second.asked.told = std::max(k->second.asked.told, t);
}

void IncomingValues::trim(int32_t done, const ValueRoles &r)
{
	std::erase_if(coming, [&](const auto &k) { return k.first.kind != V_CHECKPOINT && r.of_state(k.first) && k.first.step <= done; });
}

void IncomingValues::state_dropped(bool all, const ValueRoles &r)
{
	std::erase_if(coming, [&](const auto &k) { return k.first.kind != V_CHECKPOINT && (all || r.of_state(k.first)); });
}

void IncomingValues::trim_heads(int32_t top, const ValueRoles &r)
{
	std::erase_if(coming, [&](const auto &k) { return r.head_input(k.first) && k.first.step <= top; });
}

void IncomingValues::drop_checkpoints_below(int32_t below)
{
	std::erase_if(coming, [&](const auto &k) { return k.first.kind == V_CHECKPOINT && k.first.step < below; });
}

void IncomingValues::allreduce_done(int32_t step, uint32_t allreduce)
{
	std::erase_if(coming, [&](const auto &kv) {
		const ValueName &n = kv.first;
		return (n.kind == V_PARTIAL || n.kind == V_SUM) && n.allreduce == allreduce && n.step == step;
	});
}

// ---- AskedPeers

bool AskedPeers::overdue(int x, const NodeClock &clock, const Settings &set) const
{
	auto p = pulled_at.find(x);
	if (p == pulled_at.end())
		return false;
	const int k = std::min(unanswered(x), 6);
	return clock.reached(p->second + std::min<uint64_t>(ms_ns(set.poll_ms), (ms_ns(set.quiet_ms) + answer_time(x)) << k));
}

bool AskedPeers::ask_due(int x, const NodeClock &clock, const Settings &set) const
{
	if (pulled_at.count(x))
		return overdue(x, clock, set);
	auto a = asked.find(x);
	if (a == asked.end() || !a->second.answered || a->second.again)
		return true;
	return clock.reached(a->second.answered + ms_ns(set.poll_ms));
}

void AskedPeers::asked_now(int x, uint64_t now)
{
	Peer &a = asked[x];
	a.unanswered = pulled_at.count(x) ? a.unanswered + 1 : 0;
	a.again = false;
	pulled_at[x] = now;
}

void AskedPeers::answered(int x, uint64_t now)
{
	if (auto p = pulled_at.find(x); p != pulled_at.end()) {
		answered_in[x] = now - std::min(now, p->second);
		pulled_at.erase(p);
	}
	Peer &a = asked[x];
	a.answered = now;
	a.unanswered = 0;
}

void AskedPeers::answered_by_value(int x, uint64_t now)
{
	auto p = pulled_at.find(x);
	if (p == pulled_at.end())
		return;
	answered_in[x] = now - std::min(now, p->second);
	pulled_at.erase(p);
	if (auto a = asked.find(x); a != asked.end())
		a->second.unanswered = 0;
}

// ---- ValueWait

PullReply ValueWait::reply(const ValueName &n, int x) const
{
	const MissingValue *m = missing(n);
	if (!m)
		return (PullReply)0;
	auto a = m->answers.find(x);
	return a != m->answers.end() ? a->second : (PullReply)0;
}

bool ValueWait::dead_end(const ValueName &n, const std::vector<int> &there, const Directory &directory, const ValueRoles &r) const
{
	if (!r.may_dead_end(n))
		return false;
	const MissingValue *m = missing(n);
	if (!m)
		return false;
	bool passed = false;
	for (int x : there) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || a->second == HAS || a->second == COMING)
			return false;
		if (!r.makes(directory[x].shard, n))
			continue;
		if (a->second == PASSED)
			passed = true;
		else if (a->second != NO_HOPE)
			return false;
	}
	return passed;
}

bool ValueWait::checkpoint_dead_end(const ValueName &n, const std::vector<int> &there, const IncomingValues &incoming) const
{
	const MissingValue *m = missing(n);
	if (!m)
		return false;
	const IncomingValue *k = incoming.of(n);
	for (int x : there) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || a->second == HAS || a->second == COMING || (k && k->from.count(x)))
			return false;
	}
	return true;
}

bool ValueWait::still_coming(const NodeClock &clock, const ValueRoles &r, const Settings &set) const
{
	for (const ValueName &n : block)
		if (auto it = last_in.find(r.group(n)); it != last_in.end() && !clock.reached(it->second + ms_ns(set.quiet_ms)))
			return true;
	return false;
}

ValueName ValueWait::pulled_as(const ValueName &n, const IncomingValues &incoming, const ValueRoles &r, const Layout &lay) const
{
	if (n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S) {
		const ValueName s = r.sum_of(n);
		const PiecePull *f = piece_pull(s);
		if (incoming.has(s) && (!f || !f->round))
			return s;
	}
	return n;
}

bool ValueWait::answers_ask(const ValueName &grp, int x, const ValueRoles &r) const
{
	auto v = value_from.find(grp);
	return (v != value_from.end() && v->second == x) ||
	       std::any_of(pulls.begin(), pulls.end(), [&](const auto &f) { return f.second.node == x && r.group(f.first) == grp; });
}

bool ValueWait::asked_for(const ValueName &grp, const AskedPeers &asked, const NodeClock &clock, const Settings &set) const
{
	auto v = value_from.find(grp);
	if (v == value_from.end() || !asked.pulled(v->second) || asked.overdue(v->second, clock, set))
		return false;
	return asked.unanswered(v->second) == 0;
}

bool ValueWait::wait_for(std::vector<ValueName> w, uint64_t now, const Settings &set, const IncomingValues &incoming)
{
	if (w == block)
		return false;
	auto of_step = [](std::vector<ValueName> v) {
		std::erase_if(v, [](const ValueName &n) { return n.kind == V_CHECKPOINT; });
		return v;
	};
	const bool stuck = stuck_ && of_step(w) == of_step(block);
	block = std::move(w);
	unblock(now, set, incoming);
	stuck_ = stuck;
	return true;
}

void ValueWait::wait_ends(uint64_t now, const Settings &set, const IncomingValues &incoming)
{
	unblock(now, set, incoming);
	block.clear();
}

void ValueWait::unblock(uint64_t now, const Settings &set, const IncomingValues &incoming)
{
	t_block = now;
	asked_made_ = false;
	missing_.clear();
	t_no = 0;
	stuck_ = wide_ = false;
	t_wide = 0;
	std::erase_if(pulls, [&](const auto &f) { return !incoming.has(f.first); });	// pulled, still coming
	value_from.clear();
	std::erase_if(last_in, [&](const auto &e) { return now - e.second >= ms_ns(set.quiet_ms); });
}

void ValueWait::answer(const ValueName &n, int x, PullReply a, bool straight, uint64_t until, uint64_t now)
{
	MissingValue &m = missing_[n];
	if (a == COMING)
		m.coming_until = std::max(m.coming_until, until);
	else if (a == HAS && straight)
		m.said_has.insert(x);
	auto [w, fresh] = m.answers.try_emplace(x, a);
	if (fresh || w->second != a) {	// a checkpoint's holder that has not: the next asked at once (BulkPulling::checkpoint_asked)
		w->second = a;
		t_no = now;
	}
}

bool ValueWait::last_pull_over(const ValueName &t, int missing, bool came_from_it)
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

void ValueWait::round_done(const ValueName &t)
{
	PiecePull &f = pulls[t];
	f.tried.clear();
	f.node = -1;
	f.again = false;
	f.round = true;
}

void ValueWait::pulling_from(const ValueName &t, int x, bool again, int missing, uint64_t now)
{
	PiecePull &f = pulls[t];
	f.again = again;
	f.node = x;
	f.t = now;
	f.missing = missing;
}

}	// namespace protocol
