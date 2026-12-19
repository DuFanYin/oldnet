// Who pushes what a shard makes, of a request on this node (pushing_nodes.h).
#include "protocol/node/delivery/pushing_nodes.h"

#include <algorithm>
#include <map>
#include <optional>
#include <tuple>


namespace protocol {

// Pushing, by the records: one node of a shard pushes each value (Settings::pushing_nodes; a slice two: pushing_nodes_of): of
// those the evidence shows furthest along, its partial sums (their slices, its slices of the sums) the lowest-numbered,
// what its stage hands on and the copies of its checkpoints the highest-numbered (pushes_by_record). In several racks
// (Layout) a value that goes by multicast (ValueRoles::multicast) goes to the takers of each rack from the shard's pushing
// nodes in that rack; to a rack with none, from the shard's pushing nodes as with one rack; to a rack with fewer than the
// value's number (one of a slice's two), the rest from the pushing nodes of the racks after it, in turn. Any other value,
// a partial sum's slices too, comes from the shard's pushing nodes as with one rack. This is the one rule (pushes_to) by
// which the pushing nodes push and the takers wait.

// Node x is catching up: it took a KV cache, and has not begun a step since whose input came other than pulled whole,
// or has and its record has not said so yet. This node knows it of itself at once; of another node by its latest
// record, and by its asking this node for a KV cache, until a record of it taken later says otherwise.
bool catching_up(const NodeRequest &c, int x, const NodeContext &node)
{
	if (x == node.id)
		return c.kv_cache.catching_up();
	const PeerStatus *p = c.peers.of(x);
	const bool rec = p && p->attempt == c.attempt;
	if (rec && p->catching)
		return true;
	const std::optional<uint64_t> s = c.arrivals.kv_cache_asked_at(x);
	return s && (!rec || p->at <= *s);
}

// Node x pushes what its shard makes, by the evidence this node has (of itself: its own KV cache): an all-reduce's
// partial sums and the tokens, when it is one of the lowest-numbered Settings::pushing_nodes of its shard whose records
// say able to progress and that are not behind; what the stage hands on and the checkpoints (output), when it is one
// of the highest-numbered as many. At an attempt's start, before a node's record of it came, a node the load's records
// say is ready on the shard counts as able to progress for two poll periods. In a rack (rack, not -1): of the nodes of
// the shard in it. Behind, while one of them is neither: catching up (catching_up), or later than the least late of
// those not catching up by more than missing_timeout_ms (lateness): its pushes would come later than its takers wait.
static const PeerStatus *record_of(const NodeRequest &c, int y, const NodeContext &node)
{
	const PeerStatus *p = c.peers.of(y);
	return y != node.id && p && p->attempt == c.attempt ? p : nullptr;
}

// At an attempt's start each node taking part tells its record of it within a poll period: until two have passed, a node
// without one counts as able to progress if it is alive (pushes_by_record)
static uint64_t records_due_ns(const Settings &set)
{
	return 2 * ms_ns(set.poll_ms);
}

// A record is told every poll period: a candidate's is one taken within two and a half (docs/protocol.md, "Pushing");
// an older one does not make its node a pushing node
static uint64_t renewed_ns(const Settings &set)
{
	return 5 * ms_ns(set.poll_ms) / 2;
}

// How late this node is: how much later than another node of its shard it did the step that node last told it did, of
// each whose record is renewed and says able to progress: by when it did that step itself, or, not done yet, by now. A
// record tells when its node did its step (RequestStatus::done_ago_ms) and a node keeps when it did its last steps
// (KvCacheState::done_at), so the two times are of one step: nodes that go together differ by the moments between one's
// doing it and the other's, a slow one by what it is slower, though it makes that up each step while its stage waits
// for the next and is never a step behind. A node a step or more ahead of the told step is not late on it. Measured when
// the node tells its neighbours, and told (KvCacheState::tell_late): every node, this one too, judges whether it pushes
// by what its latest record says, so that who pushes changes for all at once.
int32_t lateness(const NodeRequest &c, const NodeContext &node)
{
	if (!c.kv_cache.held() || node.shard < 0)
		return 0;
	const uint64_t now = node.now();
	uint64_t late = 0;
	for (int y : node.directory.ready_on(node.shard)) {
		const PeerStatus *p = record_of(c, y, node);
		if (!p || !p->can_progress || now - p->at > renewed_ns(node.set) || p->done < 0 || !p->done_at)
			continue;
		const uint64_t mine = c.kv_cache.done() >= p->done ? c.kv_cache.done_at(p->done) : now;
		if (mine > p->done_at)
			late = std::max(late, mine - p->done_at);
	}
	return (int32_t)std::min<uint64_t>(late / 1000000, INT32_MAX);
}

bool pushes_by_record(const NodeRequest &c, int x, bool output, int most, int rack, const NodeContext &node)
{
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard;
	if (q < 0)
		return false;
	auto in = [&](int y) { return rack < 0 || node.layout.rack_of(y) == rack; };
	const uint64_t now = node.now();
	std::vector<int> on;	// the others able to progress on q (in the rack)
	if (q == node.shard && x != node.id && c.kv_cache.can_progress(node.ready, c.wait) && in(node.id))
		on.push_back(node.id);
	const bool young = now - c.t_attempt < records_due_ns(node.set);
	auto candidate = [&](int y) {	// its record able to progress and renewed, or none yet at the start
		const PeerStatus *p = record_of(c, y, node);
		return p ? p->can_progress && now - p->at <= renewed_ns(node.set) : young && node.contacts.alive(y, now);
	};
	if (x != node.id && !candidate(x))	// not a candidate itself
		return false;
	for (int y : node.directory.ready_on(q))
		if (y != x && y != node.id && candidate(y) && in(y))
			on.push_back(y);
	auto late = [&](int y) {
		const PeerStatus *p = record_of(c, y, node);
		return y == node.id ? c.kv_cache.late_ms() : p ? p->late_ms : 0;
	};
	std::optional<int32_t> least;	// of those not catching up: the least late, and so not behind
	for (int y : on)
		if (!catching_up(c, y, node))
			least = std::min(least.value_or(INT32_MAX), late(y));
	if (!catching_up(c, x, node))
		least = std::min(least.value_or(INT32_MAX), late(x));
	auto behind = [&](int a) {
		return least && (catching_up(c, a, node) || late(a) > *least + node.set.missing_timeout_ms);
	};
	if (behind(x))
		return false;
	int before = 0, after = 0;
	for (int y : on)
		if (!behind(y)) {
			before += y < x;
			after += y > x;
		}
	return (output ? after : before) < (most < 0 ? node.set.pushing_nodes : most);
}

// How many nodes of a shard push value n: Settings::pushing_nodes, and a slice (of a partial sum or of the sum) from
// Settings::slice_pushing_nodes at least. A slice is mostly one datagram, which has no parity: from one pushing node each slice
// missing is pulled, after the evidence or missing_timeout_ms, and a node taking in 30 slices an all-reduce loses one most
// all-reduces at a loss of 1%; from two the other copy comes, and the sooner (a round waits on its slowest sender).
// Every node of its rank takes it in twice, which costs its core (allreduce_ms counts it). Measured at 1120 nodes,
// 1% loss: 6.3 s a decode token from two, about 10.4 s from one; with no loss one saves 3% (docs/protocol.md, Pushing).
int pushing_nodes_of(const ValueName &n, const Settings &set)
{
	return n.slice && set.pushing_nodes > 0 ? std::max(set.pushing_nodes, set.slice_pushing_nodes) : set.pushing_nodes;
}

// Node x pushes value n, which its shard makes, to node y, by the records this node has. With one rack, or of a value
// that goes one by one: x is one of the shard's pushing nodes. Of a value that goes by multicast: x is one of the pushing
// nodes of the shard in y's rack (pushes_by_record, of the shard's nodes there); y's rack has none, and x is one of the
// shard's pushing nodes, as with one rack (its takers' only copies come from the nodes the shard's roles give them); or
// y's rack has fewer than the value's number (pushing_nodes_of: one of a slice's two) and x makes up for it: of the
// pushing nodes of the shard in the other racks, each of its own rack's, taken by rack in turn from the one after y's
// (then by number), x is among the first as many as y's rack lacks. Such a copy only adds to the one there, and the
// sooner of the two counts (a slice is a datagram, without parity), so a slow node making it up delays nothing; the turn
// spreads them: while every rack has a node of the shard, a node makes up for one rack at most. The pushing nodes push by
// it, and the takers wait by it for a push (pushes_value_here); x pushes to the takers of its own rack whenever it pushes
// to any (a shard's pushing node is one of its rack's).
bool pushes_to(const NodeRequest &c, int x, const ValueName &n, int y, const NodeContext &node)
{
	const bool output = ValueRoles::output(n);
	const int most = pushing_nodes_of(n, node.set);
	if (!node.roles().pushed_per_rack(n))
		return pushes_by_record(c, x, output, most, -1, node);
	const int d = node.layout.rack_of(y), e = node.layout.rack_of(x);
	if (e == d)
		return pushes_by_record(c, x, output, most, d, node);
	const int q = x == node.id ? node.shard : node.directory[x].shard;
	std::vector<int> nodes = node.directory.ready_on(q);
	if (q == node.shard)
		nodes.push_back(node.id);
	nodes.push_back(x);
	std::sort(nodes.begin(), nodes.end());
	nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
	int here = 0;
	for (int z : nodes)
		if (node.layout.rack_of(z) == d)
			here += pushes_by_record(c, z, output, most, d, node);
	if (here >= most)
		return false;
	if (here == 0)	// none in y's rack: the shard's pushing nodes, as with one rack
		return pushes_by_record(c, x, output, most, -1, node);
	if (!pushes_by_record(c, x, output, most, e, node))
		return false;
	std::vector<std::tuple<bool, int, int>> others;	// the other racks' pushing nodes: (rack before d, rack, node), in turn after d
	for (int z : nodes) {
		const int r = node.layout.rack_of(z);
		if (r != d && (z == x || pushes_by_record(c, z, output, most, r, node)))
			others.emplace_back(r < d, r, z);
	}
	std::sort(others.begin(), others.end());
	const auto at = std::find_if(others.begin(), others.end(), [&](const auto &o) { return std::get<2>(o) == x; });
	return at - others.begin() < most - here;
}

// of the takers, those node x pushes value n to (pushes_to: the same for every taker of a rack)
std::vector<int> pushed_by(const NodeRequest &c, int x, const ValueName &n, const std::vector<int> &takers, const NodeContext &node)
{
	if (!node.roles().pushed_per_rack(n))
		return pushes_by_record(c, x, ValueRoles::output(n), pushing_nodes_of(n, node.set), -1, node) ? takers : std::vector<int>{};
	std::map<int, bool> by;	// by rack
	std::vector<int> out;
	for (int y : takers) {
		auto k = by.find(node.layout.rack_of(y));
		if (k == by.end())
			k = by.emplace(node.layout.rack_of(y), pushes_to(c, x, n, y, node)).first;
		if (k->second)
			out.push_back(y);
	}
	return out;
}

// node x pushes what its shard makes (output: what the stage hands on, the checkpoints), to the takers of its rack
// at least: a node that is busy so, its link up carrying that. In several racks as pushes_to has it for what
// goes by multicast: by its rack's nodes an all-reduce's values and what the last stage hands on, else by all its
// shard's. (Of the node, not of a value: a partial sum's slices, which go one by one, are not told apart here.)
bool pushes_here(const NodeRequest &c, int x, bool output, const NodeContext &node)
{
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard;
	const bool multicast = !output || (q >= 0 && node.layout.last_stage(q));
	return pushes_by_record(c, x, output, -1, node.layout.several_racks() && multicast ? node.layout.rack_of(x) : -1, node);
}

bool pushes_value_here(const NodeRequest &c, int x, const ValueName &n, const NodeContext &node)
{
	return node.layout.is_node(x) && node.directory[x].shard >= 0 && node.roles().makes(node.directory[x].shard, n) &&
	       pushes_to(c, x, n, node.id, node);
}

}	// namespace protocol
