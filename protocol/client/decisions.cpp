#include "protocol/client/decisions.h"

#include <algorithm>
#include <set>
#include <tuple>

using namespace base;

namespace protocol {

// ---- ShardSummary

// the shards' nodes by the view; for each request the view tells of, on each shard the ready nodes whose record says
// they hold a state of it
ShardSummary::ShardSummary(const Layout &l, const Settings &s, uint32_t req_id, const View &v) : lay(l), set(s), req_id(req_id), v(v)
{
	ready_.resize(lay.S);
	loading_.resize(lay.S);
	for (const auto &[n, x] : v) {
		if (x->rec.shard < 0 || x->rec.shard >= lay.S)
			continue;
		(x->rec.ready ? ready_ : loading_)[x->rec.shard].push_back(n);
		for (const RequestStatus &sd : x->rec.requests)
			goods_[sd.req_id].resize(lay.S);
	}
	goods_[req_id].resize(lay.S);
	for (auto &[k, g] : goods_)
		for (int q = 0; q < lay.S; q++)
			for (int n : ready_[q]) {
				const RequestStatus *sd = said(v.at(n).rec, k);
				if (sd && sd->done != NO_STATE)
					g[q].push_back(n);
			}
}

void ShardSummary::without(int n)
{
	for (size_t q = 0; q < ready_.size(); q++) {
		std::erase(ready_[q], n);
		std::erase(loading_[q], n);
		for (auto &[k, g] : goods_)
			std::erase(g[q], n);
	}
}

// By the node's newest record, one its storage has written (it outlives a restart). Any holder (any_holder); without it
// only a giver of the shard (Layout::gives_checkpoint): one on the shard, or storing it by the layout, as one that left
// the shard dropped it.
int32_t ShardSummary::common_checkpoint(bool fresh_only) const
{
	int32_t now_common = -1;
	if (set.checkpoint_every <= 0)
		return now_common;
	std::vector<std::map<int32_t, std::set<int>>> at(lay.S);	// by shard, by step: the holders that have it
	for (const auto &[n, s] : v)
		for (const CheckpointEntry &c : s->rec.checkpoints)
			if (c.req_id == req_id && c.shard >= 0 && c.shard < lay.S && c.written &&
			    (set.any_holder || lay.gives_checkpoint(n, s->rec.shard, c.shard)) && !(fresh_only && v.quiet(n)))
				at[c.shard][c.step].insert(n);
	for (const auto &[st, g0] : at[0]) {
		bool all = true;
		for (int q = 0; q < lay.S && all; q++)
			all = at[q].count(st) > 0;
		if (all)
			now_common = std::max(now_common, st);
	}
	return now_common;
}

// ---- Assignments

bool Assignments::stores(const NodeRecord &r, int q)
{
	return std::find(r.stores.begin(), r.stores.end(), q) != r.stores.end();
}

// A node that refuses an assignment answers with its record as it is then, as it answers a poll: the shard is decided
// again with it (it shows why: the node has moved on, or its record changed)
uint64_t Assignments::refused(int n, int shard)
{
	uint64_t asked = 0;
	auto a = sent.find(n);
	if (a != sent.end() && a->second.shard == shard)
		asked = a->second.t;
	sent.erase(n);
	pend.erase(shard);
	return asked;
}

// An assignment is over once the node's record has another version; or once the node has answered a poll sent after it
// with the record it was sent for: the period's poll goes out after its decisions, so the assignment did not reach the
// node before that poll did (lost, or the refusal answering it lost), and its shard is decided again at once (a copy
// that comes late moves the node all the same: the shard has one node more); or three periods on, when the node does
// not answer. A fetch is over when its node is ready, on another shard, or gone.
void Assignments::refresh(View &v)
{
	const uint64_t now = v.now();
	const uint64_t P = ms_ns(set.poll_ms);
	for (auto it = sent.begin(); it != sent.end();) {
		const ViewEntry *f = v.of(it->first);
		const bool moved = f && f->rec.version != it->second.version;
		const bool missed = !moved && v.nodes().of(it->first).poll > it->second.poll;
		if (missed)
			pend.erase(it->second.shard);
		if (now - it->second.t > 3 * P || moved || missed)
			it = sent.erase(it);
		else
			++it;
	}
	for (const auto &[n, x] : sent)
		v.without(n);
	for (auto it = fetching_.begin(); it != fetching_.end();) {
		const ViewEntry *f = v.of(it->first);
		const bool over = v.gone(it->first) || (f && (f->rec.ready || f->rec.shard != it->second.first));
		it = over ? fetching_.erase(it) : std::next(it);
	}
}

// Shard q has no node: none ready on it or loading it by the answers, none assigned it lately (refresh), and every node
// last known on it not there by the latest poll (absent). all_gone: none is ready on it or loading it, and every node last
// known on it is gone: they are then all polled in every poll (the client probes them), so that the decision has them
// on one poll (polling only those not on the latest poll would have the backoff take the others out of the next, one
// shard's nodes taking turns); while an assignment is pending too: the assignment found lost (refresh) has the shard
// decided again at once, on the latest poll
bool Assignments::without_node(int q, const ShardSummary &pic, const PollSchedule &polls, bool &all_gone) const
{
	const View &v = pic.view();
	all_gone = false;
	if (!pic.ready(q).empty() || !pic.loading(q).empty())
		return false;
	bool on_poll = true;
	for (int n = 0; n < lay.N; n++)
		if (v.nodes().shard_of(n) == q) {
			if (!v.gone(n))
				return false;
			on_poll = on_poll && polls.absent(n, v);
		}
	all_gone = true;
	auto pd = pend.find(q);
	return on_poll && !(pd != pend.end() && v.now() - pd->second < 3 * ms_ns(set.poll_ms));
}

// Who can go to shard q (possible_moves), those that store it first, then those in a domain where q has no node (the
// copies of a shard in as many domains as they can: Layout), then those in the domain that has most of q's stage, then
// by number
std::vector<Assignments::Move> Assignments::movable(int q, const ShardSummary &pic, bool blind) const
{
	const View &v = pic.view();
	std::vector<Move> out = possible_moves(pic, blind);
	// The nodes of q's stage are those the picture has on its shards, ready or loading (a node assigned
	// in this period is left out of the picture), by domain. A node of the stage in another domain than the
	// node that takes q over gets each partial sum from it, and it gets theirs, as a copy of its own: a
	// multicast reaches one domain. With one domain, or none given, no node is in another.
	std::map<int, int> in;
	int on_stage = 0;
	for (int r = 0; r < lay.P; r++) {
		const int qq = lay.shard(lay.stage(q), r);
		for (const auto *list : { &pic.ready(qq), &pic.loading(qq) })
			for (int n : *list) {
				in[lay.domain_of(n)]++;
				on_stage++;
			}
	}
	auto copy_there = [&](int x) {	// q has a node in x's domain
		for (const auto *list : { &pic.ready(q), &pic.loading(q) })
			for (int n : *list)
				if (lay.same_domain(n, x))
					return true;
		return false;
	};
	auto key = [&](int x) {
		auto u = in.find(lay.domain_of(x));
		return std::make_tuple(!stores(v.at(x).rec, q), copy_there(x), on_stage - (u == in.end() ? 0 : u->second), x);
	};
	std::sort(out.begin(), out.end(), [&](const Move &a, const Move &b) { return key(a.node) < key(b.node); });
	return out;
}

// The nodes that can go to another shard, by shard: on each, not one that stays (stayers_of, msg.h: for each request
// the good node farthest on, the lowest-numbered of those as far; with no request there, the lowest-numbered node), nor
// a quiet one; none of a shard where a node that stays is quiet (it would be relied on as the one that stays on a record
// of unknown age). A state farther on along the same chain is all that the others could become. blind: a broken client
// (the simulation's), which moves any node, a shard's lowest-numbered good one too.
std::vector<Assignments::Move> Assignments::possible_moves(const ShardSummary &pic, bool blind) const
{
	const View &v = pic.view();
	std::vector<Move> out;
	for (int qq = 0; qq < lay.S; qq++) {
		std::vector<StayingNode> goods;
		for (const auto &[k, g] : pic.goods())
			for (int n : g[qq])
				goods.push_back(StayingNode{ k, n, said(v.at(n).rec, k)->done });
		const ShardStayers stay = stayers_of(goods, pic.ready(qq), pic.loading(qq));
		// one that stays quiet may be gone, and another node of the shard as far on or farther than it says: none
		// goes. One that stays and is not quiet is as far on as any that goes, by the node's guard; a quiet node
		// that does not stay, farther on than its record says or gone, changes nothing for those that go
		if ((stay.lowest >= 0 && v.quiet(stay.lowest)) ||
		    std::any_of(stay.keep.begin(), stay.keep.end(), [&](const StayingNode &k) { return v.quiet(k.node); }))
			continue;
		for (const auto *list : { &pic.ready(qq), &pic.loading(qq) })
			for (int n : *list) {
				if (v.quiet(n))
					continue;
				if (blind || !stay.stays(n))
					out.push_back(Move{ n, stay.keep });
			}
	}
	return out;
}

// A ready one before one that is moving itself (its record says it is loading a shard: it may be given up, and it is
// busy), of those the one this client has the fewest fetches going from (a source's link and storage are shared by its
// fetches: two from one took twice as long on 240 nodes, docs/results/runtime-240-nodes.md), then one in x's domain (the
// shard then does not cross the links between the domains), then one in the domain the fewest fetches go out of to
// another domain (its link to the rest of the network carries them all), then the lowest-numbered. That spreads the
// fetches of nodes in several domains; those of nodes in one domain share its link in, wherever they come from (in the
// simulation sixteen fetched into one domain, after a stage's domains were lost, were ready at the same time from one
// domain's nodes as from four's).
int Assignments::fetch_from(int x, int q, const View &v) const
{
	std::map<int, int> going, leaving;	// by node: the fetches going from it; by domain: those out of it
	for (const auto &[n, a] : fetching_) {
		going[a.second]++;
		if (!lay.same_domain(a.second, n))
			leaving[lay.domain_of(a.second)]++;
	}
	int from = -1;
	std::tuple<bool, int, bool, int> best;
	for (const auto &[n, s] : v) {
		const bool away = !lay.same_domain(n, x);
		const std::tuple<bool, int, bool, int> k = { !s->rec.ready, going[n], away, away ? leaving[lay.domain_of(n)] : 0 };
		if (n != x && stores(s->rec, q) && !v.quiet(n) && (from < 0 || k < best)) {
			from = n;
			best = k;
		}
	}
	return from;
}

void Assignments::assigned(int x, int q, uint64_t version, int from, uint64_t now, uint32_t poll)
{
	if (from >= 0)
		fetching_[x] = { q, from };
	pend[q] = now;
	sent[x] = Sent{ version, now, poll, q };
}

}	// namespace protocol
