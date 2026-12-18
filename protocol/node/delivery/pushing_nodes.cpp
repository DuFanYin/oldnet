// Who pushes what a shard makes, of a request on this node (pushing_nodes.h).
#include "protocol/node/delivery/pushing_nodes.h"

#include <algorithm>
#include <map>


namespace protocol {

// Pushing, by the records: one node of a shard pushes each value (Settings::pushing_nodes; a slice two: pushing_nodes_of): of
// those the evidence shows furthest along, its partial sums (their slices, its slices of the sums) the lowest-numbered,
// what its stage hands on the highest-numbered (pushes_by_record). In several racks (Layout) a value that goes by
// multicast (ValueRoles::multicast) goes to the takers of each rack from the shard's pushing node in that rack, and from
// the shard's pushing node where the shard has none; any other value, a partial sum's slices too, comes from the shard's
// pushing nodes as with one rack. This is the one rule (pushes_to) by which the pushing nodes push and the takers wait.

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
// the shard in it. Behind: more than a step short of another, steps compared as of one time; or catching up
// (catching_up) while another is not.
static const PeerStatus *record_of(const NodeRequest &c, int y, const NodeContext &node)
{
	const PeerStatus *p = c.peers.of(y);
	return y != node.id && p && p->attempt == c.attempt ? p : nullptr;
}

// Node a is more than a step short of node b, as of one time (behind, above): this node's own step now with any
// record; a record with this node's own step done when it was taken (PeerStatus::mine), or with a record taken no
// later
static bool more_than_a_step_short(const NodeRequest &c, int a, int b, const NodeContext &node)
{
	const PeerStatus *pa = record_of(c, a, node), *pb = record_of(c, b, node);
	if (a == node.id)
		return pb && pb->done != no_step && c.kv_cache.done() != no_step && pb->done > c.kv_cache.done() + 1;
	if (!pa || pa->done == no_step)
		return false;
	if (b == node.id)
		return pa->mine != no_step && pa->done < pa->mine - 1;
	return pb && pb->done != no_step && pb->at <= pa->at && pa->done < pb->done - 1;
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

bool pushes_by_record(const NodeRequest &c, int x, bool output, int most, int rack, const NodeContext &node)
{
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard;
	if (q < 0)
		return false;
	auto short_of = [&](int a, int b) { return more_than_a_step_short(c, a, b, node); };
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
	const bool some_level =
		!catching_up(c, x, node) || std::any_of(on.begin(), on.end(), [&](int y) { return !catching_up(c, y, node); });
	auto behind = [&](int a) {
		if (some_level && catching_up(c, a, node))
			return true;
		if (a != x && short_of(a, x))
			return true;
		for (int b : on)
			if (b != a && short_of(a, b))
				return true;
		return false;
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

// Node x pushes value n, which its shard makes, to node y, by the records this node has: of a value that goes by
// multicast, x is one of the pushing nodes of the shard in y's rack (pushes_by_record, of the shard's nodes there), or the
// shard has none there and x is one of its pushing nodes. With one rack, or of a value that goes one by one: x is one of
// the shard's pushing nodes. The pushing nodes push by it, and the takers wait by it for a push (pushes_value_here); x pushes to the takers
// of its own rack whenever it pushes to any (a shard's pushing node is one of its rack's).
bool pushes_to(const NodeRequest &c, int x, const ValueName &n, int y, const NodeContext &node)
{
	const bool output = ValueRoles::output(n);
	const int most = pushing_nodes_of(n, node.set);
	if (!node.roles().pushed_per_rack(n))
		return pushes_by_record(c, x, output, most, -1, node);
	const int d = node.layout.rack_of(y);
	if (node.layout.rack_of(x) == d)
		return pushes_by_record(c, x, output, most, d, node);
	if (!pushes_by_record(c, x, output, most, -1, node))
		return false;
	const int q = x == node.id ? node.shard : node.directory[x].shard;
	auto pushes_in_rack = [&](int z) { return z != x && node.layout.rack_of(z) == d && pushes_by_record(c, z, output, most, d, node); };
	if (q == node.shard && pushes_in_rack(node.id))
		return false;
	for (int z : node.directory.ready_on(q))
		if (z != node.id && pushes_in_rack(z))
			return false;
	return true;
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
