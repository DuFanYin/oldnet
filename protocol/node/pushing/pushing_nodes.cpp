// Who pushes what a shard makes, of a request on this node (pushing_nodes.h).
#include "protocol/node/pushing/pushing_nodes.h"

#include <algorithm>
#include <optional>


namespace protocol {

// Pushing, by the tensor-parallel groups. A shard's nodes are put in an order by the evidence this node has: the
// candidates (their records say able to progress, and are renewed) that are not behind, then those behind, then the
// rest; each by number. A stage has as many complete groups (m) as the fewest candidates any of its ranks has: the
// first m nodes of each rank, the i-th of each in group i. Within a group each node pushes what it makes for its stage
// (its partial sums whole, their slices, its slices of the sums) to its group's nodes of the other ranks: one round
// of the all-reduce, and the least any node can send in it. The nodes after the first m of a rank are hot standbys:
// they compute as the others do (their KV caches stay warm), push nothing for the stage, and are each handed the sum
// whole by a node of its shard in a group, a trip after the groups' nodes have it. Ordered by the evidence, a node
// slow by its record falls to the end of its rank, and is a hot standby where its rank has more candidates than m.
// Each node works the groups out of its own records: while two differ a value is pulled now and then.
//
// What a shard hands to another shard (what its stage hands on, the head's input and partial sums, the tokens): the
// i-th node of the taking shard has it from the (i mod n)-th of the giving shard's nodes in groups (n of them; of its
// candidates, its stage having no complete group; of its nodes, it having no candidate: the head's partial sum of a
// stage before the last is of no KV cache, and any of them makes it). A value of one datagram comes Settings::datagram_copies times, from the
// next of them in turn: from different nodes, the sooner waited for, and one lost has its copy; with fewer of them than
// copies, a node sends it again, at the end of its run (Pushing::send_in_turn), its datagrams to every other taker
// between the two, so that a burst of losses on its link takes one of them only. A value in pieces goes with its
// parity, from one node. What a stage hands on is in pieces in the model: from one node, its
// parity making up a piece lost.

// Node x is catching up: it took a KV cache, and has not begun a step since whose input came other than pulled whole,
// or has and its record has not said so yet. This node knows it of itself at once; of another node by its latest
// record (it says catching_said for pushing), and by its asking this node for a KV cache, until a record of it taken
// later says otherwise.
bool catching_up(const RequestDelivery &d, const RecordsForPushing &records, int x, const NodeContext &node)
{
	const NodeRequest &c = d.request;
	if (x == node.id)
		return d.catching.catching_up();
	const PeerStatus *p = c.heard.peers.of(x);
	const bool rec = p && p->attempt == c.attempt();
	if (rec && records.of(x) == catching_said)
		return true;
	const std::optional<uint64_t> s = d.transfer.kv_cache_asked_at(x);
	return s && (!rec || p->at <= *s);
}

static const PeerStatus *record_of(const NodeRequest &c, int y, const NodeContext &node)
{
	const PeerStatus *p = c.heard.peers.of(y);
	return y != node.id && p && p->attempt == c.attempt() ? p : nullptr;
}

// At an attempt's start each node taking part tells its record of it within a poll period: until two have passed, a node
// without one counts as a candidate if it is alive
static uint64_t records_due_ns(const Settings &set)
{
	return 2 * ms_ns(set.poll_ms);
}

// A record is told every poll period: a candidate's is one taken within two and a half (docs/protocol.md, "Pushing")
static uint64_t renewed_ns(const Settings &set)
{
	return 5 * ms_ns(set.poll_ms) / 2;
}

// How late this node is: how much longer than another node of its shard its compute side took on the step that node
// last told it did (the record says how long), of each whose record is renewed and says able to progress; a step it
// has not done yet, by its last if the two are alike (both a prompt's chunks, or both decode steps). Its compute side's
// time, its waits for the all-reduces taken off (StepComputation::computed): what makes its pushes late of itself. Not
// when it did a step: a node gets its input when its group's chain brings it (each group's nodes take the stage
// before's handoff from the same group, the token around the pipeline back to stage 0), and a node that sends more,
// whose group is later down the chain, did its steps later though it is no slower; its place taken by another, that one
// would send as much and be as late, and the groups would change back and forth. A slow node is slow on every step,
// and makes it up each step while its stage waits for the next (a count of steps cannot tell it). Measured when the
// node tells its neighbours, and told (for_pushing_now): every node, this one too, orders a shard's nodes by what their
// latest records say, so that the groups change for all at once.
int32_t lateness(const NodeRequest &c, const NodeContext &node)
{
	if (!c.kv_cache().held() || node.shard < 0)
		return 0;
	const uint64_t now = node.now();
	const int32_t done = c.kv_cache().done(), M = c.shape().M();
	auto alike = [&](int32_t i, int32_t j) { return M < 0 || (i < M) == (j < M); };
	uint64_t late = 0;
	for (int y : node.directory.ready_on(node.shard)) {
		const PeerStatus *p = record_of(c, y, node);
		if (!p || !p->can_progress || now - p->at > renewed_ns(node.set) || p->done < 0 || p->took_ms < 0)
			continue;
		const std::optional<uint64_t> mine = done >= p->done ? c.kv_cache().took(p->done)
						     : alike(done, p->done) ? c.kv_cache().took(done) : std::nullopt;
		const uint64_t theirs = ms_ns(p->took_ms);
		if (mine && *mine > theirs)
			late = std::max(late, *mine - theirs);
	}
	return (int32_t)std::min<uint64_t>(late / 1000000, catching_said - 1);
}

int32_t for_pushing_now(const RequestDelivery &d, const NodeContext &node)
{
	return d.catching.catching_up() && !d.catching.caught_up() ? catching_said : lateness(d.request, node);
}

TensorParallelGroups::TensorParallelGroups(const RequestDelivery &d, const RecordsForPushing &records, const NodeContext &node, const Link &link,
					   GroupsMemo *kept)
	: d(d), c(d.request), records(records), node(node), datagram_max((size_t)link.datagram_max), now(node.now()),
	  young(now - c.t_attempt() < records_due_ns(node.set)), memo(kept && !young ? *kept : own)
{
	const GroupsMemo::Key key{ now, node.directory.changes(), c.heard.peers.changes(), records.changes, d.transfer.asked_changes(),
				   c.attempt(), node.shard, node.ready, can_progress_from(c, node.ready), d.catching.catching_up(), true };
	if (memo.key != key) {
		memo.key = key;
		memo.orders.clear();
		memo.completes.clear();
	}
}

int32_t TensorParallelGroups::shard_of(int x) const
{
	if (x == node.id)
		return node.ready ? node.shard : -1;
	return node.layout.is_node(x) ? node.directory[x].shard : -1;
}

std::vector<int> TensorParallelGroups::ready_nodes(int32_t q) const
{
	std::vector<int> nodes = node.directory.ready_on(q);
	if (q == node.shard && node.ready)
		nodes.insert(std::lower_bound(nodes.begin(), nodes.end(), node.id), node.id);
	return nodes;
}

// A candidate: this node, if it can progress; another, if its record says able to progress and is renewed, or, at an
// attempt's start before its record of it came, if it is alive
bool TensorParallelGroups::candidate(int y) const
{
	if (y == node.id)
		return can_progress_from(c, node.ready);
	const PeerStatus *p = record_of(c, y, node);
	return p ? p->can_progress && now - p->at <= renewed_ns(node.set) : young && node.contacts.alive(y, now);
}

// Shard q's nodes that are ready there, in order: the candidates, then the rest. Behind, while one of the candidates is
// neither: catching up (catching_up), or slower than the least late of those not catching up by more than
// missing_timeout_ms (lateness, as each said: its compute side's time on a step): what it pushes would come later than
// its takers wait, whoever took its place.
const TensorParallelGroups::Order &TensorParallelGroups::order(int32_t q)
{
	auto [it, fresh] = memo.orders.try_emplace(q);
	Order &o = it->second;
	if (!fresh)
		return o;
	o.nodes = ready_nodes(q);
	auto late = [&](int y) -> int64_t {
		const PeerStatus *p = record_of(c, y, node);
		return y == node.id ? records.own : p ? records.of(y) : 0;
	};
	std::vector<int> rank(o.nodes.size(), 2);	// 0 a candidate not behind, 1 one behind, 2 none
	std::vector<char> catching(o.nodes.size(), 0);
	std::optional<int64_t> least;	// of the candidates not catching up: the least late, and so not behind
	for (size_t k = 0; k < o.nodes.size(); k++)
		if (candidate(o.nodes[k])) {
			rank[k] = 0;
			o.candidates++;
			catching[k] = catching_up(d, records, o.nodes[k], node);
			if (!catching[k])
				least = std::min(least.value_or(INT64_MAX), late(o.nodes[k]));
		}
	for (size_t k = 0; k < o.nodes.size(); k++)
		if (rank[k] == 0 && least && (catching[k] || late(o.nodes[k]) > *least + node.set.missing_timeout_ms))
			rank[k] = 1;
	std::vector<size_t> by(o.nodes.size());
	for (size_t k = 0; k < by.size(); k++)
		by[k] = k;
	std::stable_sort(by.begin(), by.end(), [&](size_t a, size_t b) { return rank[a] < rank[b]; });
	std::vector<int> sorted;
	for (size_t k : by)
		sorted.push_back(o.nodes[k]);
	o.nodes = std::move(sorted);
	return o;
}

// counted, not ordered: whether a node is a candidate does not depend on its being behind
int TensorParallelGroups::complete(int32_t g)
{
	auto [it, fresh] = memo.completes.try_emplace(g, 0);
	if (fresh) {
		int m = INT32_MAX;
		for (int r = 0; r < node.layout.P; r++) {
			const int32_t q = node.layout.shard(g, r);
			auto o = memo.orders.find(q);
			int n = 0;
			if (o != memo.orders.end())
				n = o->second.candidates;
			else
				for (int y : ready_nodes(q))
					n += candidate(y);
			m = std::min(m, n);
		}
		it->second = m;
	}
	return it->second;
}

std::vector<int> TensorParallelGroups::pool(int32_t q)
{
	if (q < 0 || q >= node.layout.S)
		return {};
	const Order &o = order(q);
	const int m = complete(node.layout.stage(q));
	const size_t n = m > 0 ? (size_t)m : o.candidates > 0 ? (size_t)o.candidates : o.nodes.size();
	return std::vector<int>(o.nodes.begin(), o.nodes.begin() + (long)n);
}

// Of an all-reduce, its partial sums whole and their slices, and the slices of its sum: within the groups, the
// group's node of the making shard to the taking shard's node of the same group (and of the next group, a datagram's
// copy); a taker is in a group by its own stage's complete groups (at the handoff the making shard's stage is the one
// before, whose nodes know the groups of the stage after by their records: every shard of it is a neighbour, Layout::
// neighbour_shards). Its sum whole: to a hot standby, from its shard's node in group (its place mod m). Anything else: from shard
// to shard by place (the i-th taker from the (i mod n)-th of the giving shard's pool). Only to a node that takes it
// (ValueRoles::taken_here, seen from its shard; a token only to stage 0), never from a node of the taker's own shard
// but the sum whole.
std::vector<int> TensorParallelGroups::sources(const ValueName &n, int y)
{
	const Layout &l = node.layout;
	const int32_t qy = shard_of(y);
	if (qy < 0 || !ValueRoles(l, qy).taken_here(n) || (n.kind == v_token && !l.first_stage(qy)))
		return {};
	enum class How { group, standby, shards } how = How::shards;
	int32_t qx = -1;
	switch (n.kind) {
	case v_partial:
		qx = n.at;
		how = ValueRoles::head_partial(n) && !l.last_stage(n.at) ? How::shards : How::group;
		break;
	case v_sum:
		qx = n.slice ? ValueRoles(l, qy).sender(n) : qy;
		how = n.slice ? How::group : How::standby;
		break;
	case v_hidden:
		qx = n.at == l.G - 1 && !l.last_stage(qy) ? l.head_from(l.stage(qy)) : l.shard(n.at, l.rank(qy));
		break;
	case v_token:
		qx = l.shard(l.G - 1, l.rank(qy));
		break;
	default:
		return {};
	}
	if (qx < 0 || (qx == qy) != (how == How::standby))
		return {};
	const std::vector<int> &nodes = order(qy).nodes;
	const auto at = std::find(nodes.begin(), nodes.end(), y);
	if (at == nodes.end())
		return {};
	const int b = (int)(at - nodes.begin());
	std::vector<int> from = pool(qx);
	if (how != How::shards) {
		const int m = complete(l.stage(qy));
		if (m == 0 || (how == How::group ? b >= m : b < m))
			return {};
	}
	if (from.empty())
		return {};
	const int copies = n.kind != v_hidden && one_datagram(n) ? std::max(1, node.set.datagram_copies) : 1;
	std::vector<int> out;
	for (int i = 0; i < copies; i++)
		out.push_back(from[((size_t)b + (size_t)i) % from.size()]);
	return out;
}

int TensorParallelGroups::sends(int x, const ValueName &n, int y)
{
	const std::vector<int> s = sources(n, y);
	return (int)std::count(s.begin(), s.end(), x);
}

bool TensorParallelGroups::pushes(int x, const ValueName &n, int y)
{
	return sends(x, n, y) > 0;
}

bool TensorParallelGroups::busy(int x)
{
	const int32_t q = shard_of(x);
	if (q < 0)
		return false;
	const std::vector<int> p = pool(q);
	return std::find(p.begin(), p.end(), x) != p.end();
}

// By its bytes, if this node has it; in pieces if pieces of it came; of the all-reduce this node computes, by the
// bytes its plan gives it (the sum whole: as many as this node's partial sum, or fewer, the head's); a token always
bool TensorParallelGroups::one_datagram(const ValueName &n) const
{
	if (n.kind == v_token)
		return true;
	if (const Value *v = c.values().of(n))
		return v->data.size() <= datagram_max;
	if (d.receiving.incoming(n) || !ValueRoles::of_allreduce(n) || !c.computing().on() || n.step != c.computing().step() ||
	    (int)n.allreduce != c.computing().allreduce())
		return false;
	for (const AllreduceSegment &s : c.computing().plan().segments)
		for (size_t k = 0; k < s.in.size(); k++)
			if (s.in[k] == n)
				return s.bytes[k] <= datagram_max;
	return n.kind == v_sum && !n.slice && c.computing().bytes() <= datagram_max;
}

// A partial sum or a slice of the sum, to the stage (of the handoff, to the next stage); the sum whole, to the shard;
// the head's partial sum of a stage before the last, to its stage's partner (Layout::head_from); what the stage hands
// on, to the nodes of this rank in the next stage; the last stage's input to the head, to each stage this shard is the
// partner of.
Route route(const ValueName &n, const Layout &layout, int32_t here)
{
	const int g = layout.stage(here), k = layout.rank(here);
	if (ValueRoles::head_partial(n) && !layout.last_stage(here))
		return Route{ true, { layout.head_from(g) } };
	if (ValueRoles::handoff_partial(n))
		return Route{ false, { g + 1 } };
	if (n.kind == v_sum && !n.slice)
		return Route{ true, { here } };
	if (n.kind == v_hidden && g == layout.G - 1) {
		Route r;
		for (int s = k; s < layout.G - 1; s += layout.P)
			r.to.push_back(s);
		return r;
	}
	if (n.kind != v_hidden)
		return Route{ false, { g } };
	return Route{ true, { layout.shard(g + 1, k) } };
}

}	// namespace protocol
