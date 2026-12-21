// Who pushes what a shard makes, of a request on this node (pushing_nodes.h; the rules: docs/protocol.md, "Pushing").
#include "protocol/node/pushing/pushing_nodes.h"

#include <algorithm>
#include <optional>


namespace protocol {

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
				   c.attempt(), node.shard, node.ready, node_can_progress(c, node.ready), d.catching.catching_up(), true };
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

// A candidate: alive and able to progress, by its record of the attempt (this node by what it tells, as the others
// take it: one definition, so that the groups agree), or with none of it yet. One
// catching up is one still, ordered last: left out, a shard whose nodes all catch up would leave its stage no group,
// nothing pushed in it, every input pulled whole, and so its nodes catching up for ever
bool TensorParallelGroups::candidate(int y) const
{
	if (y == node.id)
		return node_can_progress(c, node.ready);
	if (!node.contacts.alive(y))
		return false;
	const PeerStatus *p = c.heard.peers.of(y);
	return !p || p->attempt != c.attempt() || p->can_progress;
}

// Shard q's ready nodes: the candidates (those catching up last), then the rest, each by its place in the layout
const TensorParallelGroups::Order &TensorParallelGroups::order(int32_t q)
{
	auto [it, fresh] = memo.orders.try_emplace(q);
	Order &o = it->second;
	if (!fresh)
		return o;
	o.nodes = ready_nodes(q);
	const auto candidates = std::stable_partition(o.nodes.begin(), o.nodes.end(), [&](int y) { return candidate(y); });
	o.candidates = (int)(candidates - o.nodes.begin());
	std::stable_partition(o.nodes.begin(), candidates, [&](int y) { return !catching_up(d, y, node); });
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

// An all-reduce's partial sums and slices within the groups (a taker in a group by its own stage's groups: at the
// handoff, the next stage's), the next group's node getting a datagram's copy; its sum whole to a hot standby, from its
// shard's node in group (its place mod m); anything else from shard to shard by place. Only to a node that takes it,
// never from the taker's own shard but the sum whole.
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
