#include "protocol/coordinator/decisions.h"

#include <algorithm>
#include <set>
#include <tuple>


namespace protocol {

// ---- what the view tells

uint64_t greatest_attempt(const View &v, uint32_t request_id)
{
	uint64_t top = 0;
	for (const auto &[n, s] : v)
		if (const RequestStatus *sd = said(s->record, request_id))
			top = std::max(top, sd->attempt);
	return top;
}

int32_t last_step(const View &v, const Layout &layout, uint32_t request_id, uint64_t attempt, int32_t last_token_step)
{
	int32_t t = std::max(last_token_step, attempt_start(attempt));
	for (const auto &[n, s] : v) {
		const RequestStatus *sd = said(s->record, request_id);
		if (sd && sd->attempt == attempt && sd->done != no_step && s->record.shard >= 0 && s->record.shard < layout.S &&
		    layout.last_stage(s->record.shard))
			t = std::max(t, sd->done);
	}
	return t;
}

int32_t lowest_progress(const View &v, const Layout &layout, uint32_t request_id, uint64_t attempt)
{
	std::vector<int32_t> progress(layout.S, attempt_start(attempt));
	for (const auto &[n, s] : v) {
		const RequestStatus *sd = said(s->record, request_id);
		if (sd && sd->attempt == attempt && sd->done != no_step && s->record.shard >= 0 && s->record.shard < layout.S)
			progress[s->record.shard] = std::max(progress[s->record.shard], sd->done);
	}
	return *std::min_element(progress.begin(), progress.end());
}

// ---- ShardSummary

// the shards' nodes by the view, and the requests' attempts; a request's attempt: on each shard the nodes whose record
// says their KV cache can progress
ShardSummary::ShardSummary(const Layout &l, uint32_t request_id, uint64_t attempt, const View &v)
	: layout(l), request_id(request_id), attempt(attempt), v(v)
{
	ready_.resize(layout.S);
	loading_.resize(layout.S);
	for (const auto &[n, x] : v) {
		if (x->record.shard < 0 || x->record.shard >= layout.S)
			continue;
		(x->record.ready ? ready_ : loading_)[x->record.shard].push_back(n);
		for (const RequestStatus &sd : x->record.requests)
			attempts_[sd.request_id] = std::max(attempts_[sd.request_id], sd.attempt);
	}
	attempts_[request_id] = attempt;
	for (const auto &[k, rho] : attempts_) {
		std::vector<std::vector<int>> &g = can_progress_nodes_[k];
		g.resize(layout.S);
		for (int q = 0; q < layout.S; q++) {
			for (int n : ready_[q]) {
				const RequestStatus *sd = said(v.at(n).record, k);
				if (sd && sd->attempt == rho && sd->can_progress)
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
		for (auto &[k, g] : can_progress_nodes_)
			std::erase(g[q], n);
	}
}

// The shard's nodes are those last known on it that are not failed. Each says for itself whether it can progress
// (RequestStatus::can_progress): its KV cache's next step is not at a lost value, or with no KV cache it can have the attempt's start
// (a node loading the shard can: it takes the start once ready). One whose record the view has not (not heard of yet,
// or left out: assigned), or that has not heard of this attempt, is yet to say; a suspect one says what is of an age the
// coordinator cannot bound: the shard waits for each to say, or to have failed. A shard none of whose nodes is alive is Assign's:
// its new node takes the start.
bool ShardSummary::stalled(int q, int32_t last) const
{
	auto cannot = [&](int n) {
		const ViewEntry *f = v.of(n);
		const RequestStatus *sd = f ? said(f->record, request_id) : nullptr;
		return sd && f->record.shard == q && sd->attempt == attempt && !sd->can_progress;
	};
	bool some = false;
	for (int n = 0; n < layout.N; n++)
		if (v.nodes().shard_of(n) == q && !v.failed(n)) {
			if (v.suspect(n) || !cannot(n))
				return false;
			some = true;
		}
	return some && must_make(q, last);
}

// A step still to be made needs shard q's stage g when no node of g that is alive has done the request's last step in
// this attempt with a KV cache that can progress, and g is the last stage or the next stage needs what g hands on of the last step: it
// is needed itself, and some shard of it has no node there with a KV cache that can progress that holds the last step's input or is
// past it. A node of g that has done the last step keeps the stage's sums and what it hands on of the steps retention
// keeps (Retain: the last step's until the request is over); they stand for q's partial sums and what q would hand on (a sum is given
// for a partial sum pulled; what a stage hands on is pulled from any node of it), so the request is done without q. Of
// the last stage: a node that has done the last step has the last token. Once every shard of the next stage holds the
// last step's input, nothing g makes is asked for again. The records of the nodes there count, a suspect one's too: what
// it says it has holds a recomputation back until it has failed
bool ShardSummary::must_make(int q, int32_t last) const
{
	std::vector<char> done(layout.G, 0), holds(layout.S, 0);	// a stage past the last step; a shard holding its input
	for (const auto &[n, s] : v) {
		const int qq = s->record.shard;
		if (qq < 0 || qq >= layout.S || !s->record.ready)
			continue;
		const RequestStatus *sd = said(s->record, request_id);
		if (!sd || sd->attempt != attempt || !sd->can_progress || sd->done == no_step)
			continue;
		if (sd->done >= last)
			done[layout.stage(qq)] = holds[qq] = 1;
		else if (sd->done == last - 1 && sd->has_input)
			holds[qq] = 1;
	}
	bool next_needs = true;		// the stage after g needs g's output: none after the last stage
	for (int g = layout.G - 1; g >= layout.stage(q); g--) {
		const bool needs = !done[g] && next_needs;
		if (g == layout.stage(q))
			return needs;
		bool all_hold = true;
		for (int qq = g * layout.P; qq < (g + 1) * layout.P; qq++)
			all_hold = all_hold && holds[qq];
		next_needs = needs && !all_hold;
	}
	return true;
}

// By the node's newest record, one its storage has written (it outlives a restart), of any location
std::vector<std::set<int32_t>> ShardSummary::written(bool fresh_only) const
{
	std::vector<std::set<int32_t>> out(layout.S);
	for (const auto &[n, s] : v)
		for (const CheckpointEntry &c : s->record.checkpoints)
			if (c.request_id == request_id && c.shard >= 0 && c.shard < layout.S && c.written && !(fresh_only && v.suspect(n)))
				out[c.shard].insert(c.step);
	return out;
}

int32_t ShardSummary::completed_checkpoint(int32_t upto, bool fresh_only) const
{
	const std::vector<std::set<int32_t>> w = written(fresh_only);
	for (auto it = w[0].rbegin(); it != w[0].rend(); ++it)
		if (*it <= upto && std::all_of(w.begin(), w.end(), [&](const std::set<int32_t> &steps) { return steps.count(*it); }))
			return *it;
	return -1;
}

bool ShardSummary::stored(int32_t step, bool fresh_only) const
{
	if (step < 0)
		return true;
	const std::vector<std::set<int32_t>> w = written(fresh_only);
	return std::all_of(w.begin(), w.end(), [&](const std::set<int32_t> &steps) { return steps.count(step); });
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
// not answer. A fetch is over when its node is ready, on another shard, or failed.
void Assignments::refresh(View &v)
{
	const uint64_t now = v.now();
	const uint64_t P = ms_ns(set.poll_ms);
	for (auto it = sent.begin(); it != sent.end();) {
		const ViewEntry *f = v.of(it->first);
		const bool moved = f && f->record.version != it->second.version;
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
		const bool over = v.failed(it->first) || (f && (f->record.ready || f->record.shard != it->second.first));
		it = over ? fetching_.erase(it) : std::next(it);
	}
}

// Shard q has no node: none ready on it or loading it by the answers, none assigned it lately (refresh), and every node
// last known on it failed by the latest poll (absent). all_failed: none is ready on it or loading it, and every node last
// known on it has failed: they are then all polled in every poll (the coordinator probes them), so that the decision has them
// on one poll (polling only those not on the latest poll would have the backoff take the others out of the next, one
// shard's nodes taking turns); while an assignment is pending too: the assignment found lost (refresh) has the shard
// decided again at once, on the latest poll
bool Assignments::without_node(int q, const ShardSummary &pic, const PollSchedule &polls, bool &all_failed) const
{
	const View &v = pic.view();
	all_failed = false;
	if (!pic.ready(q).empty() || !pic.loading(q).empty())
		return false;
	bool on_poll = true;
	for (int n = 0; n < layout.N; n++)
		if (v.nodes().shard_of(n) == q) {
			if (!v.failed(n))
				return false;
			on_poll = on_poll && polls.absent(n, v);
		}
	all_failed = true;
	auto pd = pend.find(q);
	return on_poll && !(pd != pend.end() && v.now() - pd->second < 3 * ms_ns(set.poll_ms));
}

// Who can go to shard q (possible_moves), those that store it first, then those in a rack where q has no node (the
// copies of a shard in as many racks as they can: Layout), then those in the rack that has most of q's stage, then
// by number
std::vector<Assignments::Move> Assignments::movable(int q, const ShardSummary &pic) const
{
	const View &v = pic.view();
	std::vector<Move> out = possible_moves(pic);
	// The nodes of q's stage are those the picture has on its shards, ready or loading (a node assigned
	// in this period is left out of the picture), by rack. A node of the stage in another rack than the
	// node that takes q over gets each partial sum from it, and it gets theirs, as a copy of its own: a
	// multicast reaches one rack. With one rack, or none given, no node is in another.
	std::map<int, int> in;
	int on_stage = 0;
	for (int r = 0; r < layout.P; r++) {
		const int qq = layout.shard(layout.stage(q), r);
		for (const auto *list : { &pic.ready(qq), &pic.loading(qq) })
			for (int n : *list) {
				in[layout.rack_of(n)]++;
				on_stage++;
			}
	}
	auto copy_in_rack = [&](int x) {	// q has a node in x's rack
		for (const auto *list : { &pic.ready(q), &pic.loading(q) })
			for (int n : *list)
				if (layout.same_rack(n, x))
					return true;
		return false;
	};
	auto key = [&](int x) {
		auto u = in.find(layout.rack_of(x));
		return std::make_tuple(!stores(v.at(x).record, q), copy_in_rack(x), on_stage - (u == in.end() ? 0 : u->second), x);
	};
	std::sort(out.begin(), out.end(), [&](const Move &a, const Move &b) { return key(a.node) < key(b.node); });
	return out;
}

// The nodes that can go to another shard, by shard: on each, not one that stays (leave_guard, msg.h: for each request
// the good node farthest on, the lowest-numbered of those as far; with no request there, the lowest-numbered node), nor
// a suspect one; none of a shard where a node that stays is suspect (it would be relied on as the one that stays on a record
// of unknown age). A KV cache farther on along the same chain is all that the others could become.
std::vector<Assignments::Move> Assignments::possible_moves(const ShardSummary &pic) const
{
	const View &v = pic.view();
	std::vector<Move> out;
	for (int qq = 0; qq < layout.S; qq++) {
		std::vector<NodeProgress> can_progress_nodes;
		for (const auto &[k, g] : pic.can_progress_nodes())
			for (int n : g[qq])
				can_progress_nodes.push_back(NodeProgress{ k, n, pic.attempts().at(k), said(v.at(n).record, k)->done });
		const LeaveGuard stay = leave_guard(can_progress_nodes, pic.ready(qq), pic.loading(qq));
		// one that stays suspect may have failed, and another node of the shard as far on or farther than it says: none
		// goes. One that stays and is not suspect is as far on as any that goes, by the node's guard; a suspect node
		// that does not stay, farther on than its record says or failed, changes nothing for those that go
		if ((stay.lowest_ready >= 0 && v.suspect(stay.lowest_ready)) ||
		    std::any_of(stay.farthest.begin(), stay.farthest.end(), [&](const NodeProgress &k) { return v.suspect(k.node); }))
			continue;
		for (const auto *list : { &pic.ready(qq), &pic.loading(qq) })
			for (int n : *list) {
				if (v.suspect(n))
					continue;
				if (!stay.must_stay(n))
					out.push_back(Move{ n, stay.farthest });
			}
	}
	return out;
}

// A ready one before one that is moving itself (its record says it is loading a shard: it may be given up, and it is
// busy), of those the one this coordinator has the fewest fetches going from (a source's link and storage are shared by its
// fetches: two from one took twice as long on 240 nodes, docs/results/runtime-240-nodes.md), then one in x's rack (the
// shard then does not cross the links between the racks), then one in the rack the fewest fetches go out of to
// another rack (its link to the rest of the network carries them all), then the lowest-numbered. That spreads the
// fetches of nodes in several racks; those of nodes in one rack share its link in, wherever they come from (in the
// simulation sixteen fetched into one rack, after a stage's racks were lost, were ready at the same time from one
// rack's nodes as from four's).
int Assignments::fetch_from(int x, int q, const View &v) const
{
	std::map<int, int> going, leaving;	// by node: the fetches going from it; by rack: those out of it
	for (const auto &[n, a] : fetching_) {
		going[a.second]++;
		if (!layout.same_rack(a.second, n))
			leaving[layout.rack_of(a.second)]++;
	}
	int from = -1;
	std::tuple<bool, int, bool, int> argmax;
	for (const auto &[n, s] : v) {
		const bool away = !layout.same_rack(n, x);
		const std::tuple<bool, int, bool, int> k = { !s->record.ready, going[n], away, away ? leaving[layout.rack_of(n)] : 0 };
		if (n != x && stores(s->record, q) && !v.suspect(n) && (from < 0 || k < argmax)) {
			from = n;
			argmax = k;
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
