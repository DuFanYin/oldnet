// Whether nodes are there (membership.h, Prober): what was heard of each, probes, and checks. A check
// is a direct probe, then witnesses: nodes off the node's access switch, each on a switch of its own,
// asked to probe it from where they are. A node is judged gone when it does not answer, witnesses on
// GONE_LEAVES switches cannot reach it, and none can; there when it or a witness answers; unsettled
// when no witness answers this node (it may be the one cut off). The Prober only judges, and keeps
// each node's last verdict with its time: who reads one says since when it counts (judged), so none is
// read stale, and how often a node is checked is its callers' to bound (Membership::look).
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

void Prober::heard_from(int n)
{
	if (n >= 0 && n < c.lay.N && n != c.id)
		heard[n] = c.now;
}

bool Prober::quiet(int n, uint64_t ns) const
{
	auto it = heard.find(n);
	if (it == heard.end())
		return c.now - c.started > std::max(ns, c.beats(START_GRACE_BEATS));
	return c.now - it->second > ns;
}

uint32_t Prober::ping(int target, int ask_seat)
{
	const uint32_t k = ++nonce;
	pings[k] = Ping{ target, c.now + c.beats(PROBE_BEATS), false, Answer{} };
	Msg p = c.msg(MSG_PING);
	p.h.seq = k;
	p.h.to = ask_seat;
	if (ask_seat >= 0 && c.is_primary() && c.seat() == ask_seat)
		p.data = c.d.have({});	// a primary asking about its own seat says what it has of it
	c.send(target, std::move(p));
	return k;
}

const Answer *Prober::answer(uint32_t k) const
{
	auto it = pings.find(k);
	return it != pings.end() && it->second.acked ? &it->second.said : nullptr;
}

Poll Prober::poll(const std::vector<int> &nodes, int ask_seat, uint64_t wait)
{
	Poll p;
	for (int n : nodes)
		if (n != c.id)
			p.asked[ping(n, ask_seat)] = n;
	p.until = c.now + wait;
	return p;
}

void Prober::collect(Poll &p) const
{
	for (const auto &[k, n] : p.asked)
		if (!p.got.count(n))
			if (const Answer *a = answer(k))
				p.got[n] = *a;
}

bool Prober::over(const Poll &p) const
{
	return c.now >= p.until || p.got.size() >= p.asked.size();
}

void Prober::check(int n, int ask_seat)
{
	if (checks.count(n))
		return;
	Check k;
	k.direct = ping(n, ask_seat);
	k.deadline = c.now + c.beats(PROBE_BEATS);
	checks[n] = k;
}

const Prober::Verdict *Prober::judged(int n, uint64_t since) const
{
	auto it = verdicts.find(n);
	return it != verdicts.end() && it->second.at >= since ? &it->second : nullptr;
}

// a probe answered: if it was one for another node (a witness's), that node is told
void Prober::on_ack(const Msg &m, const Answer &a)
{
	auto it = pings.find(m.h.seq);
	if (it != pings.end() && it->second.target == m.h.src) {
		it->second.acked = true;
		it->second.said = a;
	}
	auto w = witnessing.find(m.h.seq);
	if (w != witnessing.end() && w->second.target == m.h.src) {
		Msg a = c.msg(MSG_PING_REQ_ACK);
		a.h.seq = w->second.asker_nonce;
		const int32_t r[2] = { w->second.target, 1 };
		a.data.assign((const char *)r, (const char *)r + sizeof(r));
		c.send(w->second.asker, std::move(a));
		witnessing.erase(w);
	}
}

// asked to probe a node from here
void Prober::on_req(const Msg &m)
{
	int32_t target;
	if (m.data.size() < sizeof(target) || m.h.src < 0 || m.h.src >= c.lay.N)
		return;
	memcpy(&target, m.data.data(), sizeof(target));
	if (target < 0 || target >= c.lay.N || target == c.id)
		return;
	const uint32_t k = ping(target, -1);
	witnessing[k] = Witness{ m.h.src, m.h.seq, target, c.now + c.beats(PROBE_BEATS) };
}

void Prober::on_req_ack(const Msg &m)
{
	int32_t r[2];
	if (m.data.size() < sizeof(r))
		return;
	memcpy(r, m.data.data(), sizeof(r));
	auto it = checks.find(r[0]);
	if (it == checks.end())
		return;
	auto a = it->second.asked.find(m.h.seq);
	if (a == it->second.asked.end())
		return;
	if (r[1])
		it->second.said_there++;
	else
		it->second.gone_leaves.insert(c.lay.leaf[a->second]);
	it->second.asked.erase(a);
}

// witnesses for a check of target: nodes off its access switch, each on a switch of its own; those
// heard from lately first (one that is gone too cannot answer either way: after a mass loss, random
// ones leave a check unsettled), at random among them (others next time); with one switch only (a
// star), nodes on it
std::vector<int> Prober::witnesses(int target)
{
	const uint64_t lately = c.beats(2 * AE_BEATS);
	std::map<int, std::vector<int>> fresh, stale;	// by switch (a star: by node)
	const bool star = c.lay.leaves() == 1;
	for (int n = 0; n < c.lay.N; n++)
		if (n != target && n != c.id && (star || c.lay.leaf[n] != c.lay.leaf[target]))
			(quiet(n, lately) ? stale : fresh)[star ? n : c.lay.leaf[n]].push_back(n);
	auto draw = [&](size_t k) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL + (uint64_t)c.id;
		return (size_t)((rng >> 33) % k);
	};
	std::vector<int> out;
	std::set<int> used;			// switches
	for (auto *pools : { &fresh, &stale }) {
		std::vector<std::pair<int, std::vector<int> *>> left;
		for (auto &[l, v] : *pools)
			if (!used.count(l))
				left.push_back({ l, &v });
		while ((int)out.size() < WITNESSES && !left.empty()) {
			const size_t i = draw(left.size());
			const std::vector<int> &v = *left[i].second;
			out.push_back(v[draw(v.size())]);
			used.insert(left[i].first);
			left.erase(left.begin() + i);
		}
	}
	return out;
}

// checks whose time is up: a direct probe unanswered goes to witnesses; the witnesses' answers settle
// it; probes for others unanswered are answered "not reached"
void Prober::due()
{
	const int need = std::min(GONE_LEAVES, std::max(1, c.lay.leaves() - 1));
	for (auto it = checks.begin(); it != checks.end();) {
		const int n = it->first;
		Check &k = it->second;
		const Answer *direct = answer(k.direct);
		const bool acked = direct != nullptr;
		if (k.phase == 1 && !acked && c.now >= k.deadline) {
			k.phase = 2;
			for (int w : witnesses(n)) {
				Msg rq = c.msg(MSG_PING_REQ);
				rq.h.seq = ++nonce;
				const int32_t t = n;
				rq.data.assign((const char *)&t, (const char *)&t + sizeof(t));
				k.asked[rq.h.seq] = w;
				c.send(w, std::move(rq));
			}
			k.deadline = c.now + c.beats(2 * PROBE_BEATS);
			++it;
			continue;
		}
		const bool settled = acked || k.said_there > 0 || (k.phase == 2 && (k.asked.empty() || c.now >= k.deadline));
		if (!settled) {
			++it;
			continue;
		}
		const bool there = acked || k.said_there > 0;
		const bool gone = !there && (int)k.gone_leaves.size() >= need;
		const int v = gone ? GONE : there ? THERE : UNSETTLED;
		verdicts[n] = Verdict{ v, c.now, acked, acked ? *direct : Answer{} };
		if (!there && !gone)
			c.logf("node %d does not answer; witnesses on %zu switch(es) cannot reach it either: unsettled", n,
			       k.gone_leaves.size());
		it = checks.erase(it);
	}
	for (auto it = pings.begin(); it != pings.end();)
		it = c.now > it->second.deadline + c.beats(10) ? pings.erase(it) : std::next(it);
	for (auto it = witnessing.begin(); it != witnessing.end();) {
		if (c.now < it->second.deadline) {
			++it;
			continue;
		}
		Msg a = c.msg(MSG_PING_REQ_ACK);
		a.h.seq = it->second.asker_nonce;
		const int32_t r[2] = { it->second.target, 0 };
		a.data.assign((const char *)r, (const char *)r + sizeof(r));
		c.send(it->second.asker, std::move(a));
		it = witnessing.erase(it);
	}
}
