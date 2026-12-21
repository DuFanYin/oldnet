// Who pushes what a shard makes, of a request on this node (pushing_nodes.h).
#include "protocol/node/pushing/pushing_nodes.h"

#include <algorithm>
#include <optional>


namespace protocol {

// Pushing, by the tensor-parallel groups. A shard's nodes are put in an order by the layout: the candidates (alive,
// not catching up, and able to progress by their record of the attempt, or with no record of it yet), then the rest;
// each by its place in the layout: the nodes whose home the shard is first, by their replica (n / S), then the nodes
// moved there, by number. A stage has as many complete groups (m) as the fewest candidates any of its ranks has: the
// first m nodes of each rank, the i-th of each in group i. Within a group each node pushes what it makes for its stage
// (its partial sums whole, their slices, its slices of the sums) to its group's nodes of the other ranks: one round of
// the all-reduce, and the least any node can send in it. The nodes after the first m of a rank are hot standbys: they
// compute as the others do (their KV caches stay warm), push nothing for the stage, and are each handed the sum whole by
// a node of its shard in a group, a trip after the groups' nodes have it. Each node works the groups out of the layout
// and of its own evidence, which changes only with a fault: a node found failed (Contacts), a node that says it cannot
// progress or catches up (its record's news), a node moved (the directory). With no fault every node has the same
// groups; after one, until each has the evidence, a value is pulled now and then (a push is a hint). A node slower than
// the others is not put after them: on nodes of one kind no gain from it was measured.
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

// Node x is catching up: it took a KV cache, and has not begun a step since whose input came other than pulled whole.
// This node knows it of itself at once; of another node by its latest record of the attempt (RequestStatus::catching),
// and by its asking this node for a KV cache, until a record of it taken later says otherwise.
bool catching_up(const RequestDelivery &d, int x, const NodeContext &node)
{
	const NodeRequest &c = d.request;
	if (x == node.id)
		return d.catching.catching_up();
	const PeerStatus *p = c.heard.peers.of(x);
	const bool rec = p && p->attempt == c.attempt();
	if (rec && p->catching)
		return true;
	const std::optional<uint64_t> s = d.transfer.kv_cache_asked_at(x);
	return s && (!rec || p->at <= *s);
}

TensorParallelGroups::TensorParallelGroups(const RequestDelivery &d, const NodeContext &node, const Link &link, GroupsMemo *kept)
	: d(d), c(d.request), node(node), piece_max((size_t)link.piece_max()), memo(kept ? *kept : own)
{
	const GroupsMemo::Key key{ node.directory.changes(), c.heard.peers.standing_changes(), node.contacts.version(), d.transfer.asked_changes(),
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
	const Layout &l = node.layout;
	auto place = [&](int x) { return l.home(x) == q ? std::pair{ 0, x / l.S } : std::pair{ 1, x }; };
	std::stable_sort(nodes.begin(), nodes.end(), [&](int a, int b) { return place(a) < place(b); });
	return nodes;
}

// A candidate: alive (this node is), not catching up, and able to progress: this node by its KV cache, another by its
// record of the attempt, or with none of it yet (at the attempt's start, before its record of it came)
bool TensorParallelGroups::candidate(int y) const
{
	if (y == node.id)
		return can_progress_from(c, node.ready) && !catching_up(d, y, node);
	if (!node.contacts.alive(y) || catching_up(d, y, node))
		return false;
	const PeerStatus *p = c.heard.peers.of(y);
	return !p || p->attempt != c.attempt() || p->can_progress;
}

// Shard q's nodes that are ready there, in order: the candidates, then the rest, each by its place in the layout
const TensorParallelGroups::Order &TensorParallelGroups::order(int32_t q)
{
	auto [it, fresh] = memo.orders.try_emplace(q);
	Order &o = it->second;
	if (!fresh)
		return o;
	o.nodes = ready_nodes(q);
	o.candidates = (int)(std::stable_partition(o.nodes.begin(), o.nodes.end(), [&](int y) { return candidate(y); }) - o.nodes.begin());
	return o;
}

// counted, not ordered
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
		return v->data->size() <= piece_max;
	if (d.receiving.incoming(n) || !ValueRoles::of_allreduce(n) || !c.computing().on() || n.step != c.computing().step() ||
	    (int)n.allreduce != c.computing().allreduce())
		return false;
	for (const AllreduceSegment &s : c.computing().plan().segments)
		for (size_t k = 0; k < s.in.size(); k++)
			if (s.in[k] == n)
				return s.bytes[k] <= piece_max;
	return n.kind == v_sum && !n.slice && c.computing().bytes() <= piece_max;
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
