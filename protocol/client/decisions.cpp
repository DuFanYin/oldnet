#include "protocol/client/decisions.h"

#include <algorithm>
#include <set>
#include <tuple>

using namespace base;

namespace protocol {

// ---- ShardSummary

// the shards' nodes by the view, and the requests' attempts; a request's attempt: on each shard the nodes whose record
// says their state is usable
ShardSummary::ShardSummary(const Layout &l, const Settings &s, uint32_t req_id, uint64_t attempt, const View &v)
	: lay(l), set(s), req_id(req_id), attempt(attempt), v(v)
{
	ready_.resize(lay.S);
	loading_.resize(lay.S);
	for (const auto &[n, x] : v) {
		if (x->rec.shard < 0 || x->rec.shard >= lay.S)
			continue;
		(x->rec.ready ? ready_ : loading_)[x->rec.shard].push_back(n);
		for (const RequestStatus &sd : x->rec.requests)
			attempts_[sd.req_id] = std::max(attempts_[sd.req_id], sd.attempt);
	}
	attempts_[req_id] = attempt;
	for (const auto &[k, rho] : attempts_) {
		std::vector<std::vector<int>> &g = goods_[k];
		g.resize(lay.S);
		for (int q = 0; q < lay.S; q++) {
			for (int n : ready_[q]) {
				const RequestStatus *sd = said(v.at(n).rec, k);
				if (sd && sd->attempt == rho && sd->usable)
					g[q].push_back(n);
			}
		}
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

// Recompute decides while a shard's new node loads. With the empty state a checkpoint every node holds
// (empty_checkpoint) and the holders counted (any_holder), reachable says of a shard without a ready node, as of
// any other, whether a node of it would take a state: in an attempt from -1 the empty state, in one from a
// checkpoint one a holder in the view has. Waiting for every shard's new node to load decides nothing more, and the
// stages that are there would wait with it instead of computing again
bool ShardSummary::loading_decides() const
{
	return set.empty_checkpoint && set.any_holder;
}

// Recompute, without loading_decides: every shard has a ready node, by the view (a node assigned by this client left
// out). A shard without a node then counts as one without a state, and would be recomputed in every period until its
// node is ready. A quiet node counts: that it is there through the recomputation is no more known of a node heard a
// moment ago, and one that goes is a shard to fill (Assign), whose new node takes the attempt's start, as after any
// node lost then. Waiting for it to be heard of again holds Recompute back in most periods once the shards are many and
// answers are lost
bool ShardSummary::all_ready() const
{
	for (int q = 0; q < lay.S; q++)
		if (ready_[q].empty())
			return false;
	return true;
}

// What the shard lacks is judged here alone; whether a node of it would take a state is reachable's, whether a step
// still to be made needs the shard needed's. blind: a broken client (the simulation's), which recomputes as soon as one
// ready node of a shard has no usable state
bool ShardSummary::without_state(int q, bool blind) const
{
	const std::vector<int> &good = goods_.at(req_id)[q];
	// a node that has this attempt and whose state is not good
	auto lack = [&](int n) {
		const ViewEntry *f = v.of(n);
		if (!f)
			return false;
		const RequestStatus *sd = said(f->rec, req_id);
		return sd && sd->attempt == attempt && f->rec.shard == q && std::find(good.begin(), good.end(), n) == good.end();
	};
	if (blind)
		for (int n : ready_[q])
			if (lack(n))
				return true;
	bool is = good.empty();
	for (int n : ready_[q])
		is = is && lack(n);
	for (int n = 0; n < lay.N && is; n++)	// a quiet node: by its silence it is neither gone nor without a state
		if (v.nodes().shard_of(n) == q)
			is = !v.quiet(n) && (v.gone(n) || lack(n));
	return is;
}

// A step still to be made needs shard q's stage g when no node of g that is there has done the request's last step in
// this attempt with a usable state, and g is the last stage or the next stage needs what g hands on of the last step: it
// is needed itself, and some shard of it has no node there with a usable state that holds the last step's input or is
// past it. A node of g that has done the last step keeps the stage's sums and what it hands on of every step until the
// last stage is steps_kept beyond them (Keep); they stand for q's partial sums and what q would hand on (a sum is given
// for a partial sum pulled; what a stage hands on is pulled from any node of it), so the request is done without q. Of
// the last stage: a node that has done the last step has the last token. Once every shard of the next stage holds the
// last step's input, nothing g makes is asked for again. The records of the nodes there count, a quiet one's too: what
// it says it has holds a recomputation back until it is gone
bool ShardSummary::needed(int q, int32_t last, bool blind) const
{
	if (blind)
		return true;
	std::vector<char> done(lay.G, 0), holds(lay.S, 0);	// a stage past the last step; a shard holding its input
	for (const auto &[n, s] : v) {
		const int qq = s->rec.shard;
		if (qq < 0 || qq >= lay.S || !s->rec.ready)
			continue;
		const RequestStatus *sd = said(s->rec, req_id);
		if (!sd || sd->attempt != attempt || !sd->usable || sd->done == NO_STATE)
			continue;
		if (sd->done >= last)
			done[lay.stage(qq)] = holds[qq] = 1;
		else if (sd->done == last - 1 && sd->has_input)
			holds[qq] = 1;
	}
	bool next_needs = true;		// the stage after g needs g's output: none after the last stage
	for (int g = lay.G - 1; g >= lay.stage(q); g--) {
		const bool needs = !done[g] && next_needs;
		if (g == lay.stage(q))
			return needs;
		bool all_hold = true;
		for (int qq = g * lay.P; qq < (g + 1) * lay.P; qq++)
			all_hold = all_hold && holds[qq];
		next_needs = needs && !all_hold;
	}
	return true;
}

// In an attempt from -1, the empty state while no node of q is stuck (empty_checkpoint) and the kept line is not past
// it; a checkpoint of q from the attempt's start to Get's bound, not of a step before the one before the line, farther
// than every state of q a ready node of q says it is stuck at, held by a node in the view, not a dead end it remembers
// (any_holder: the same as PollSchedule::holders_for tells it; without it no checkpoint counts, as no node is told where
// one is). The line counts once a node of q that is there is ready, which takes by it (Get); a shard whose nodes are
// all gone by the view, its new node loading, waits for that node as before the line. Recomputing meanwhile would gain little (the
// stages after q cannot compute without it; only those before it compute a prompt's chunks again) and would throw
// away what may yet come: the nodes taken to be gone may be on the other side of a cut that heals during the load,
// their states then going on, and a step whose head waits for q's rows gets them once its new node is ready.
bool ShardSummary::reachable(int q, const RememberedDeadEnds &dead_ends, int32_t hi, int32_t line) const
{
	const int32_t s = attempt_start(attempt);
	int32_t stuck = NO_STATE;
	for (const auto &[n, x] : v) {
		const RequestStatus *sd = said(x->rec, req_id);
		if (x->rec.shard == q && x->rec.ready && sd && sd->attempt == attempt && sd->done != NO_STATE && !sd->usable)
			stuck = std::max(stuck, sd->done);
	}
	bool by_line = false;	// a ready node of q that is there
	for (int n : ready_[q])
		by_line = by_line || !v.gone(n);
	if (set.empty_checkpoint && s < 0 && stuck == NO_STATE && (!by_line || line <= 0))
		return true;
	if (!set.any_holder)
		return false;
	int32_t lo = stuck == NO_STATE ? s : std::max(s, stuck + 1);
	if (by_line)
		lo = std::max(lo, line - 1);
	for (const auto &[c, hs] : v.nodes().holders_of(q, v))
		if (c >= lo && c <= hi && !dead_ends.remembered_dead(q, c, hs))
			return true;
	return false;
}

std::vector<int> ShardSummary::broken(const RememberedDeadEnds &dead_ends, int32_t last, int32_t hi, int32_t line, bool blind,
				      std::vector<int> *lacking) const
{
	std::vector<int> out;
	for (int q = 0; q < lay.S; q++)
		if (without_state(q, blind) && needed(q, last, blind)) {
			if (lacking)
				lacking->push_back(q);
			if (!reachable(q, dead_ends, hi, line))
				out.push_back(q);
		}
	return out;
}

// By the node's newest record, one its storage has written (it outlives a restart). Any holder (any_holder); without it
// only a giver of the shard (Layout::gives_checkpoint): one on the shard, or storing it by the layout, as one that left
// the shard dropped it. The start: not a dead end it remembers, unless a holder it was not found at says it has it.
int32_t ShardSummary::common_checkpoint(bool fresh_only, const RememberedDeadEnds &dead_ends) const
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
		for (int q = 0; q < lay.S && all; q++) {
			auto f = at[q].find(st);
			all = f != at[q].end() && !dead_ends.remembered_dead(q, st, f->second);
		}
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

// The nodes that can go to another shard, by shard: on each, not the node that stays for any request (with no request
// there: not the lowest-numbered node), nor a quiet one; none of a shard where a node that stays is quiet (it would be
// relied on as the one that stays on a record of unknown age). The node that stays for a request is the good one
// farthest on, the lowest-numbered of those as far (farther, msg.h): a state farther on along the same chain is all
// that the others could become. blind: a broken client (the simulation's), which moves any node, a shard's
// lowest-numbered good one too.
std::vector<Assignments::Move> Assignments::possible_moves(const ShardSummary &pic, bool blind) const
{
	const View &v = pic.view();
	std::vector<Move> out;
	for (int qq = 0; qq < lay.S; qq++) {
		std::set<int> stay;
		std::vector<StayingNode> kp;
		for (const auto &[k, g] : pic.goods())
			if (!g[qq].empty()) {
				StayingNode far;
				for (int n : g[qq]) {
					const StayingNode kn{ k, n, pic.attempts().at(k), said(v.at(n).rec, k)->done };
					if (far.node < 0 || farther(kn, far))
						far = kn;
				}
				stay.insert(far.node);
				kp.push_back(far);
			}
		if (stay.empty()) {
			int lo = -1;
			for (int n : pic.ready(qq))
				lo = lo < 0 ? n : std::min(lo, n);
			if (lo < 0)
				for (int n : pic.loading(qq))
					lo = lo < 0 ? n : std::min(lo, n);
			stay.insert(lo);
		}
		// one that stays quiet may be gone, and another node of the shard as far on or farther than it says: none
		// goes. One that stays and is not quiet is as far on as any that goes, by the node's guard; a quiet node
		// that does not stay, farther on than its record says or gone, changes nothing for those that go
		if (std::any_of(stay.begin(), stay.end(), [&](int n) { return n >= 0 && v.quiet(n); }))
			continue;
		for (const auto *list : { &pic.ready(qq), &pic.loading(qq) })
			for (int n : *list) {
				if (v.quiet(n))
					continue;
				if (blind || !stay.count(n))
					out.push_back(Move{ n, kp });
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
