// Who pushes what a shard makes, of a request on this node (pushers.h).
#include "protocol/node/pushers.h"

#include <algorithm>
#include <map>

using namespace base;

namespace protocol {

// Pushing, by the records: one node of a shard pushes each value (Settings::pushers; a slice two: pushers_of): of
// those the evidence shows furthest along, its partial sums (their slices, its slices of the sums) the lowest-numbered,
// what its stage hands on the highest-numbered (pushes_by_record). In several domains (Layout) a value that goes by
// multicast (ValueRoles::multicast) goes to the takers of each domain from the shard's pusher in that domain (a
// multicast reaches its domain only), and from the shard's pusher where the shard has none; a value that goes to its
// takers one by one comes from the shard's pushers as with one domain. Each domain's own pusher saves the multicast's
// copies to the other domains; a value sent one by one costs its sender as much from any domain, and from a pusher
// in each domain it would make each domain a pipeline of its own (stage g's copy there feeding stage g + 1's there),
// at its own pace, while how far the last stage is (top) is one for the request: the domains behind the fastest
// would be fed and trimmed by it. So what crosses from a stage to the next, a token, a checkpoint, has one pusher,
// and every copy of the next stage takes the same. So too a partial sum's slices, which go one by one to the nodes of
// their rank's shard: from the shard's two pushers to every copy of the rank, in whatever domain, as with one domain;
// from a pusher in each domain to its own domain's copy alone, each domain's copies would make an all-reduce of
// their own, with no second copy of a slice against its loss, and the domains' all-reduces would drift apart with
// nothing to hold them together. This is the one rule (pushes_to) by which the pushers push and the takers wait.

// Node x is catching up: it took a state, and has not begun a step since whose input came other than pulled whole,
// or has and its record has not said so yet. This node knows it of itself at once; of another node by its latest
// record, and by its asking this node for a state, until a record of it taken later says otherwise.
bool catching_up(const NodeRequest &c, int x, const NodeFacts &node)
{
	if (x == node.id)
		return c.state.catching_up();
	const PeerStatus *p = c.peers.of(x);
	const bool rec = p && p->attempt == c.attempt;
	if (rec && p->catching)
		return true;
	const std::optional<uint64_t> s = c.arrivals.state_asked_at(x);
	return s && (!rec || p->at <= *s);
}

// Node x pushes what its shard makes, by the evidence this node has (of itself: its own state): an all-reduce's
// partial sums and the tokens, when it is one of the lowest-numbered Settings::pushers nodes of its shard whose
// records say usable and that are not behind; what the stage hands on and the checkpoints (output), when it is
// one of the highest-numbered as many. A shard with one such node: it pushes everything, as before; with two, the
// stage's all-reduces do not wait on a link up that carries the stage's output to the next stage's nodes, nor
// a checkpoint, and the other node's link up is used. At an attempt's start, before a node's record of it came, a
// node the load's records say is ready on the shard counts as usable for two poll periods (each node taking part
// tells its record within one): else each would take itself for the only one, and push. In a domain (domain, not
// -1): of the nodes of the shard in it.
// Behind, a node that would push late, so that the nodes that take what it pushes would wait for nothing:
// - more than a step short of another (one that ran again after being stopped). Steps are compared as of one
//   time, as a node's steps done only grow: a record with this node's own step done when it was taken, or with a
//   record taken no later; this node's own step now with any record. A record is told once a poll period, and
//   while the nodes go together it is as many steps short of what they have done since as the steps done in
//   between, several when steps are short: compared with what is newer, every node would take the others for
//   ones catching up, and each would push;
// - catching up (catching_up), while another is not: it took a state, so it starts from a step its shard has
//   passed. An input pulled whole is no such evidence: it shows that the input's push did not come (a cut from its
//   pusher makes a node pull every input whole, level with the others or ahead; a pusher gone makes every taker
//   pull it). Behind by less than a step is not judged otherwise.
// No message more when nothing fails: what tells of a node catching up goes only after a fault.
// Node y's record in the request's attempt (none of this node)
static const PeerStatus *record_of(const NodeRequest &c, int y, const NodeFacts &node)
{
	const PeerStatus *p = c.peers.of(y);
	return y != node.id && p && p->attempt == c.attempt ? p : nullptr;
}

// Node a is more than a step short of node b, as of one time (behind, above): this node's own step now with any
// record; a record with this node's own step done when it was taken (PeerStatus::mine), or with a record taken no
// later
static bool more_than_a_step_short(const NodeRequest &c, int a, int b, const NodeFacts &node)
{
	const PeerStatus *pa = record_of(c, a, node), *pb = record_of(c, b, node);
	if (a == node.id)
		return pb && pb->done != NO_STATE && c.state.done() != NO_STATE && pb->done > c.state.done() + 1;
	if (!pa || pa->done == NO_STATE)
		return false;
	if (b == node.id)
		return pa->mine != NO_STATE && pa->done < pa->mine - 1;
	return pb && pb->done != NO_STATE && pb->at <= pa->at && pa->done < pb->done - 1;
}

// At an attempt's start each node taking part tells its record of it within a poll period: until two have passed, a node
// without one counts as usable if it is there (pushes_by_record)
static uint64_t records_due_ns(const Settings &set)
{
	return 2 * ms_ns(set.poll_ms);
}

// A record is told every poll period: a candidate's is one taken within two and a half (docs/protocol.md, "Pushing");
// an older one does not make its node a pusher
static uint64_t renewed_ns(const Settings &set)
{
	return 5 * ms_ns(set.poll_ms) / 2;
}

bool pushes_by_record(const NodeRequest &c, int x, bool output, int most, int domain, const NodeFacts &node)
{
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard;
	if (q < 0)
		return false;
	auto short_of = [&](int a, int b) { return more_than_a_step_short(c, a, b, node); };
	auto in = [&](int y) { return domain < 0 || node.lay.domain_of(y) == domain; };
	const uint64_t now = node.now();
	std::vector<int> on;	// the others usable on q (in the domain)
	if (q == node.shard && x != node.id && c.usable(node) && in(node.id))
		on.push_back(node.id);
	const bool young = now - c.t_attempt < records_due_ns(node.set);
	auto candidate = [&](int y) {	// its record usable and renewed, or none yet at the start
		const PeerStatus *p = record_of(c, y, node);
		return p ? p->usable && now - p->at <= renewed_ns(node.set) : young && node.contacts.there(y, now);
	};
	if (x != node.id && !candidate(x))	// not a candidate itself
		return false;
	for (int y : node.directory.holders(q))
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
	return (output ? after : before) < (most < 0 ? node.set.pushers : most);
}

// How many nodes of a shard push value n: Settings::pushers, and a slice (of a partial sum or of the sum) from
// Settings::slice_pushers at least. A slice is mostly one datagram, which has no parity: from one pusher each slice
// lost is pulled, after the evidence or quiet_ms, and a node taking in 30 slices an all-reduce loses one most
// all-reduces at a loss of 1%; from two the other copy comes, and the sooner (a round waits on its slowest sender).
// Every node of its rank takes it in twice, which costs its core (allreduce_ms counts it). Measured at 1120 nodes,
// 1% loss: 6.3 s a decode token from two, about 10.4 s from one; with no loss one saves 3% (docs/protocol.md, Pushing).
int pushers_of(const ValueName &n, const Settings &set)
{
	return n.slice && set.pushers > 0 ? std::max(set.pushers, set.slice_pushers) : set.pushers;
}

// Node x pushes value n, which its shard makes, to node y, by the records this node has: of a value that goes by
// multicast, x is one of the pushers of the shard in y's domain (pushes_by_record, of the shard's nodes there), or the
// shard has none there and x is one of its pushers. With one domain, or of a value that goes one by one: x is one of
// the shard's pushers. The pushers push by it, and the takers wait by it for a push (pusher_of); x pushes to the takers
// of its own domain whenever it pushes to any (a shard's pusher is one of its domain's).
bool pushes_to(const NodeRequest &c, int x, const ValueName &n, int y, const NodeFacts &node)
{
	const bool output = ValueRoles::output(n);
	const int most = pushers_of(n, node.set);
	if (!node.lay.several_domains() || !node.roles().multicast(n))
		return pushes_by_record(c, x, output, most, -1, node);
	const int d = node.lay.domain_of(y);
	if (node.lay.domain_of(x) == d)
		return pushes_by_record(c, x, output, most, d, node);
	if (!pushes_by_record(c, x, output, most, -1, node))
		return false;
	const int q = x == node.id ? node.shard : node.directory[x].shard;
	auto pushes_there = [&](int z) { return z != x && node.lay.domain_of(z) == d && pushes_by_record(c, z, output, most, d, node); };
	if (q == node.shard && pushes_there(node.id))
		return false;
	for (int z : node.directory.holders(q))
		if (z != node.id && pushes_there(z))
			return false;
	return true;
}

// of the takers, those node x pushes value n to (pushes_to: the same for every taker of a domain)
std::vector<int> pushed_by(const NodeRequest &c, int x, const ValueName &n, const std::vector<int> &takers, const NodeFacts &node)
{
	if (!node.lay.several_domains() || !node.roles().multicast(n))
		return pushes_by_record(c, x, ValueRoles::output(n), pushers_of(n, node.set), -1, node) ? takers : std::vector<int>{};
	std::map<int, bool> by;	// by domain
	std::vector<int> out;
	for (int y : takers) {
		auto k = by.find(node.lay.domain_of(y));
		if (k == by.end())
			k = by.emplace(node.lay.domain_of(y), pushes_to(c, x, n, y, node)).first;
		if (k->second)
			out.push_back(y);
	}
	return out;
}

// node x pushes what its shard makes (output: what the stage hands on, the checkpoints), to the takers of its domain
// at least: a node that is busy so, its link up carrying that. In several domains as pushes_to has it for what
// goes by multicast: by its domain's nodes an all-reduce's values and what the last stage hands on, else by all its
// shard's. (Of the node, not of a value: a partial sum's slices, which go one by one, are not told apart here.)
bool pushes_here(const NodeRequest &c, int x, bool output, const NodeFacts &node)
{
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard;
	const bool multicast = !output || (q >= 0 && node.lay.last_stage(q));
	return pushes_by_record(c, x, output, -1, node.lay.several_domains() && multicast ? node.lay.domain_of(x) : -1, node);
}

bool pusher_of(const NodeRequest &c, int x, const ValueName &n, const NodeFacts &node)
{
	return node.lay.is_node(x) && node.directory[x].shard >= 0 && node.roles().makes(node.directory[x].shard, n) &&
	       pushes_to(c, x, n, node.id, node);
}

}	// namespace protocol
