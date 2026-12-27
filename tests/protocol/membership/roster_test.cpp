// Tests of Roster (protocol/membership/roster.h): which of a node's two entries stands, when a node has an entry, the
// digest, and how two rosters are made equal. Two stages of two shards, nine nodes (node n's home is n mod 4), and a
// requester, which keeps no roster.
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "protocol/membership/peer_records.h"
#include "protocol/membership/roster.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = make_block_layout(2, 2, 9, 1);
const Timing timing;
const int32_t requester = layout.N;

GroupConfig make_config()
{
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	return group_config;
}
const uint64_t retry_interval = timing.retry_interval(make_config().link);

// An endpoint with its roster. It makes its datagrams as a node does: its stamp, the echo of the last stamp it heard
// from the other, its digest, and the entries to send.
struct Endpoint {
	const int32_t id;
	Incarnation incarnation;
	const GroupConfig config = make_config();
	const Env env{ id, layout, config, timing, 0 };
	const Graph &graph = env.graph;
	Placement placement{ graph };
	Roster roster{ env, placement };
	uint64_t clock = 0;
	std::map<int32_t, Stamp> heard_stamps;
	size_t sent_count = 0;  // how many entries it has sent
	Endpoint(int32_t id, Incarnation incarnation)
		: id(id),
		  incarnation(incarnation)
	{
	}
	void set_own(int32_t shard, const StorageDiff &storage_diff = {}, std::vector<int32_t> shards = {})
	{
		roster.set_own_entry(incarnation, shard, storage_diff, std::move(shards));
	}
	Datagram make_datagram(int32_t node, uint64_t now, size_t room = max_datagram_bytes)
	{
		Datagram datagram;
		datagram.sender = id;
		datagram.stamp = Stamp{ incarnation, ++clock };
		if (auto heard = heard_stamps.find(node); heard != heard_stamps.end())
			datagram.echo = heard->second;
		datagram.roster_digest = roster.digest();
		datagram.roster_entries = roster.entries_to_send(node, room, now, true);
		if (!datagram.roster_entries.empty())
			roster.record_sent(node, datagram.stamp.time, now);
		sent_count += datagram.roster_entries.size();
		return datagram;
	}
	bool hear(const Datagram &datagram, uint64_t now)
	{
		heard_stamps[datagram.sender] = datagram.stamp;
		return roster.record_datagram(datagram, incarnation, now);
	}
	bool lists_itself() const { return roster.find_entry(id) != nullptr; }
	size_t entry_count() const  // how many nodes its roster has an entry for
	{
		size_t count = 0;
		for (int32_t node = 0; node < layout.N; node++)
			count += roster.find_entry(node) != nullptr;
		return count;
	}
	uint64_t computed_digest() const  // the digest, computed anew from the entries
	{
		uint64_t hash = 0;
		for (int32_t node = 0; node < layout.N; node++)
			if (const RosterEntry *entry = roster.find_entry(node))
				hash ^= roster_entry_digest(*entry);
		return hash;
	}
};

// `asker` asks `answerer`, which answers, and they go on as long as one should send a datagram back. Returns how many
// were sent.
int exchange_datagrams(Endpoint &asker, Endpoint &answerer, uint64_t now, size_t room = max_datagram_bytes)
{
	answerer.hear(asker.make_datagram(answerer.id, now, room), now);
	bool has_reply = asker.hear(answerer.make_datagram(asker.id, now, room), now);
	int count = 2;
	for (Endpoint *sender = &asker, *receiver = &answerer; has_reply && count < 100;
		std::swap(sender, receiver), count++)
		has_reply = receiver->hear(sender->make_datagram(receiver->id, now, room), now);
	return count;
}

StorageDiff storing(int32_t shard)
{
	StorageDiff diff;
	diff.add_extra(shard);
	return diff;
}

}  // namespace

// Of a node's two entries the later one stands: by incarnation, then by version.
TEST(roster_keeps_the_later_of_two_entries)
{
	const RosterEntry entry{ 3, Incarnation{ 1, 5 }, 4, 3, {}, {} },
		higher_version{ 3, Incarnation{ 1, 5 }, 5, 0, {}, {} },
		later_number{ 3, Incarnation{ 2, 1 }, 0, 3, {}, {} },
		later_nonce{ 3, Incarnation{ 1, 6 }, 0, 3, {}, {} };
	CHECK(higher_version.is_later_than(entry) && !entry.is_later_than(higher_version) &&
		!entry.is_later_than(entry));
	CHECK(later_number.is_later_than(higher_version));
	CHECK(!higher_version.is_later_than(later_number));
	CHECK(later_nonce.is_later_than(higher_version));
	CHECK(later_number.is_later_than(later_nonce));
	CHECK(roster_entry_digest(entry) == roster_entry_digest(RosterEntry(entry)) &&
		roster_entry_digest(entry) != roster_entry_digest(higher_version) &&
		roster_entry_digest(entry) != roster_entry_digest(later_nonce));
	// The one that comes last is not the one that stands.
	Endpoint node_b(2, Incarnation{ 1, 1 });
	Datagram datagram;
	datagram.sender = 0;
	datagram.stamp = Stamp{ Incarnation{ 1, 9 }, 1 };
	datagram.roster_entries = { higher_version, entry };
	node_b.hear(datagram, 1);
	CHECK(node_b.entry_count() == 1 && *node_b.roster.find_entry(3) == higher_version &&
		node_b.placement.guest_shard_of(3) == 0);
	datagram.stamp.time = 2;
	datagram.roster_entries = { entry, later_number };
	node_b.hear(datagram, 2);
	CHECK(*node_b.roster.find_entry(3) == later_number && node_b.placement.guest_shard_of(3) == -1 &&
		node_b.roster.digest() == roster_entry_digest(later_number));
}

// A node that is as the layout says has no entry anywhere. Once it said otherwise it keeps its entry, even when it is
// as the layout says again: another roster may have the one before.
TEST(roster_has_no_entry_for_a_node_that_is_as_the_layout_says)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 });
	node_a.set_own(1);
	node_a.set_own(1, {}, { 1 });  // values of its own shard are asked of it anyway
	CHECK(node_a.entry_count() == 0);
	CHECK(node_a.roster.digest() == 0);
	CHECK(!node_a.lists_itself());
	CHECK(node_a.make_datagram(2, 1).roster_entries.empty());
	CHECK(exchange_datagrams(node_a, node_b, 1) == 2);
	CHECK(node_b.entry_count() == 0);
	CHECK(node_a.sent_count == 0);
	CHECK(node_b.sent_count == 0);
	node_a.set_own(3);
	CHECK(node_a.lists_itself());
	CHECK(node_a.entry_count() == 1);
	CHECK(node_a.roster.find_entry(1)->version == 1);
	CHECK(node_a.roster.find_entry(1)->shard == 3);
	CHECK(node_a.placement.guest_shard_of(1) == -1);  // its own placement has it at its home
	node_a.set_own(3);                                // said again: the same entry
	CHECK(node_a.roster.find_entry(1)->version == 1 && node_a.roster.version() == 1);
	node_a.set_own(3, {}, { 3, 1, 0, 0 });  // former shards: not the one it is on, nor its home
	CHECK(node_a.roster.find_entry(1)->version == 2 &&
		node_a.roster.find_entry(1)->former_shards == (std::vector<int32_t>{ 0 }));
	node_a.set_own(1);
	CHECK(node_a.entry_count() == 1);
	CHECK(node_a.roster.find_entry(1)->version == 3);
	CHECK(node_a.roster.find_entry(1)->shard == 1);
	CHECK(node_a.placement.guest_shard_of(1) == -1);
	CHECK(node_a.roster.digest() != 0);
	// One on no shard.
	Endpoint node_c(4, Incarnation{ 1, 7 });
	node_c.set_own(-1);
	CHECK(node_c.lists_itself() && node_c.roster.find_entry(4)->shard == -1 &&
		node_c.placement.guest_shard_of(4) == -1);
}

// A node goes from shard to shard, holding values of each one it left. Its entry lists the last twelve it left, and
// grows no longer. A shard it holds values of anew counts as the latest. Twenty stages of one shard; node 0.
TEST(roster_lists_only_the_latest_former_shards)
{
	const Layout twenty_stages = make_block_layout(20, 1, 20, 1);
	GroupConfig group_config;
	group_config.model = ModelShape(twenty_stages.G);
	const Env env{ 0, twenty_stages, group_config, timing, 0 };
	Placement placement{ env.graph };
	Roster roster{ env, placement };
	std::vector<int32_t> held_shards;  // shards 1, 2, ..., the latest first
	size_t longest = 0;
	for (int32_t shard = 1; shard <= 14; shard++) {
		// on this shard, having left those before it
		roster.set_own_entry(Incarnation{ 1, 5 }, shard, {}, held_shards);
		const RosterEntry &entry = *roster.find_entry(0);
		const int32_t count = std::min(shard - 1, (int32_t)max_former_shards);
		CHECK((int32_t)entry.former_shards.size() == count &&
			std::is_sorted(entry.former_shards.begin(), entry.former_shards.end()) &&
			(count == 0 ||
				(entry.former_shards.front() == shard - count &&
					entry.former_shards.back() == shard - 1)));
		CHECK(shard <= (int32_t)max_former_shards + 1 ? roster_entry_bytes(entry) > longest
							      : roster_entry_bytes(entry) == longest);
		longest = roster_entry_bytes(entry);
		held_shards.insert(held_shards.begin(), shard);
	}
	held_shards.erase(held_shards.begin());  // on 14, having left 13 to 1; it goes back to 1 and leaves it again
	held_shards.insert(held_shards.begin(), 1);
	roster.set_own_entry(Incarnation{ 1, 5 }, 14, {}, held_shards);
	CHECK(roster.find_entry(0)->former_shards == (std::vector<int32_t>{ 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 }));
}

// The digest, updated as entries change, equals one computed from the entries.
TEST(roster_digest_equals_one_computed_from_the_entries)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 }), node_c(5, Incarnation{ 1, 7 });
	CHECK(node_a.computed_digest() == 0 && node_a.roster.digest() == 0);
	node_a.set_own(3, storing(0), { 2 });
	CHECK(node_a.roster.digest() == node_a.computed_digest() && node_a.roster.digest() != 0);
	node_b.set_own(2, storing(3));
	for (uint32_t round = 0; round < 20; round++) {
		node_a.set_own((int32_t)(round % 4), round % 3 ? storing((int32_t)(round % 4)) : StorageDiff{},
			{ (int32_t)((round + 1) % 4) });
		if (round % 2)
			node_b.set_own((int32_t)(round % 3));
		exchange_datagrams(round % 3 ? node_a : node_b, round % 3 ? node_b : node_c, round);
		CHECK(node_a.roster.digest() == node_a.computed_digest() &&
			node_b.roster.digest() == node_b.computed_digest() &&
			node_c.roster.digest() == node_c.computed_digest());
	}
	exchange_datagrams(node_a, node_b, 30);
	exchange_datagrams(node_b, node_c, 30);
	CHECK(node_a.roster.digest() == node_b.roster.digest() && node_b.roster.digest() == node_c.roster.digest() &&
		node_c.entry_count() == 2);
}

// After two nodes have talked, their rosters are equal. Each was sent what it lacked, and the placement of each has
// every node where it said it is, with what it said it holds.
TEST(roster_equals_the_peers_after_an_exchange)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 }), node_c(5, Incarnation{ 1, 7 });
	node_a.set_own(3);
	node_b.set_own(2, storing(0), { 1 });
	CHECK(node_a.roster.digest() != node_b.roster.digest());
	CHECK(exchange_datagrams(node_a, node_b, 1) <= 4);
	CHECK(node_a.roster.digest() == node_b.roster.digest());
	CHECK(node_a.entry_count() == 2);
	CHECK(*node_b.roster.find_entry(1) == *node_a.roster.find_entry(1));
	CHECK(node_a.sent_count == 1 && node_b.sent_count == 1);  // what one sent is not sent back
	CHECK(node_b.placement.guest_shard_of(1) == 3 && node_b.placement.listed_nodes(3).back() == 1);
	CHECK(node_a.placement.candidate_nodes(node_a.graph.candidates(weights_name(0, 0))).back() == 2 &&
		node_a.placement.candidate_nodes(
					node_a.graph.candidates(partial_sum_name(RequestId{ requester, 1 }, 1, 0, 5)))
				.back() == 2);
	// A third node, which said nothing of itself, has no entry of its own and takes the others'.
	CHECK(exchange_datagrams(node_c, node_a, 2) <= 4);
	CHECK(node_c.roster.digest() == node_a.roster.digest());
	CHECK(node_c.entry_count() == 2);
	CHECK(node_c.sent_count == 0);
	CHECK(node_c.placement.guest_shard_of(1) == 3);
	// Equal already: nothing is sent.
	CHECK(exchange_datagrams(node_a, node_b, 3) == 2);
	CHECK(exchange_datagrams(node_c, node_b, 3) == 2);
	CHECK(node_a.sent_count == 3);
	CHECK(node_b.sent_count == 1);
	// A change of one node comes to the third through the second.
	node_a.set_own(0);
	CHECK(exchange_datagrams(node_b, node_a, 4) <= 3);
	CHECK(exchange_datagrams(node_c, node_b, 5) <= 3);
	CHECK(node_c.roster.find_entry(1)->shard == 0);
	CHECK(node_c.placement.guest_shard_of(1) == 0);
	CHECK(node_a.sent_count == 4);
	CHECK(node_b.sent_count == 2);
}

// What was sent is not sent again while its echo may be on its way, nor once it was echoed. If it was lost, it is sent
// again after a retry interval. Of what changed since, only the change is sent.
TEST(roster_sends_an_entry_again_only_if_it_was_lost)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 });
	node_a.set_own(3);
	uint64_t now = 1;
	const Datagram first = node_a.make_datagram(2, now);
	CHECK(first.roster_entries.size() == 1 && node_a.make_datagram(2, now).roster_entries.empty() &&
		node_a.make_datagram(2, now + retry_interval - 1).roster_entries.empty());
	now += retry_interval;
	const Datagram second = node_a.make_datagram(2, now);  // the first was lost
	CHECK(second.roster_entries == first.roster_entries && node_a.make_datagram(2, now + 1).roster_entries.empty());
	// equal now: nothing to send back
	CHECK(!node_b.hear(second, now) && node_b.roster.digest() == node_a.roster.digest());
	CHECK(!node_a.hear(node_b.make_datagram(1, now), now) &&
		node_a.make_datagram(2, now + retry_interval).roster_entries.empty() &&
		node_a.make_datagram(2, now + 10 * retry_interval).roster_entries.empty());
	// Another entry: only that one is sent.
	Datagram datagram;
	datagram.sender = 0;
	datagram.stamp = Stamp{ Incarnation{ 1, 9 }, 1 };
	datagram.roster_entries = { RosterEntry{ 5, Incarnation{ 1, 2 }, 1, 0, {}, {} } };
	node_a.hear(datagram, now);
	const Datagram third = node_a.make_datagram(2, now);
	CHECK(third.roster_entries == datagram.roster_entries && node_a.entry_count() == 2);
	// This node's own entry changes before that was echoed: both are sent, the lost one and the new.
	node_a.set_own(0);
	now += retry_interval;
	const Datagram fourth = node_a.make_datagram(2, now);
	CHECK(fourth.roster_entries.size() == 2 && fourth.roster_entries[0] == datagram.roster_entries[0] &&
		fourth.roster_entries[1] == *node_a.roster.find_entry(1));
	// A node that is not responsive is sent nothing until it speaks.
	Endpoint silent(4, Incarnation{ 1, 8 });
	CHECK(node_a.roster.entries_to_send(4, max_datagram_bytes, now, false).empty());
	CHECK(node_a.hear(silent.make_datagram(1, now), now) &&
		node_a.roster.entries_to_send(4, max_datagram_bytes, now, false).size() == 2);
}

// More entries than fit one datagram: the latest changed first, the next ones as those are echoed, each once.
TEST(roster_as_many_as_fit)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 });
	Datagram datagram;
	datagram.sender = 0;
	datagram.stamp = Stamp{ Incarnation{ 1, 9 }, 1 };
	for (int32_t node = 3; node < 9; node++)
		datagram.roster_entries.push_back(RosterEntry{ node, Incarnation{ 1, 2 }, 1, (node + 1) % 4, {}, {} });
	node_a.hear(datagram, 1);
	const size_t two = 1 + 2 * roster_entry_bytes(datagram.roster_entries[0]);
	const Datagram first = node_a.make_datagram(2, 1, two);
	CHECK(first.roster_entries.size() == 2 && first.roster_entries[0].node == 8 &&
		first.roster_entries[1].node == 7);
	// they still differ: it answers, so that the next ones come
	CHECK(node_b.hear(first, 1) && node_b.entry_count() == 2);
	const Datagram answer = node_b.make_datagram(1, 1, two);
	CHECK(answer.roster_entries.empty() && node_a.hear(answer, 1));
	const Datagram next = node_a.make_datagram(2, 1, two);
	CHECK(next.roster_entries.size() == 2 && next.roster_entries[0].node == 6 && next.roster_entries[1].node == 5);
	node_b.hear(next, 1);
	CHECK(exchange_datagrams(node_b, node_a, 1, two) <= 4);
	CHECK(node_b.roster.digest() == node_a.roster.digest());
	CHECK(node_b.entry_count() == 6);
	CHECK(node_a.sent_count == 6);
	CHECK(node_b.sent_count == 0);
	CHECK(node_a.make_datagram(2, 1 + retry_interval, 0).roster_entries.empty());
}

// A node starts again as the layout says and has no entry, but another node keeps the one of its earlier incarnation.
// Once it sees that one it keeps its own, and the other node takes it.
TEST(roster_replaces_an_entry_of_an_earlier_incarnation)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 }), node_c(3, Incarnation{ 1, 7 });
	node_a.set_own(3, storing(0));
	exchange_datagrams(node_a, node_b, 1);
	CHECK(node_b.placement.guest_shard_of(1) == 3 && node_b.entry_count() == 1);
	Endpoint restarted(1, Incarnation{ 2, 9 });
	restarted.set_own(1);
	CHECK(!restarted.lists_itself() && restarted.roster.digest() == 0);
	CHECK(exchange_datagrams(restarted, node_b, 2) <= 4 && restarted.lists_itself() &&
		restarted.roster.digest() == node_b.roster.digest());
	CHECK(node_b.entry_count() == 1);
	CHECK(node_b.roster.find_entry(1)->incarnation == (Incarnation{ 2, 9 }));
	CHECK(node_b.roster.find_entry(1)->version == 0);
	CHECK(node_b.placement.guest_shard_of(1) == -1);
	CHECK(node_b.placement.candidate_nodes(node_b.graph.candidates(weights_name(0, 0))) ==
		Placement(node_b.graph).candidate_nodes(node_b.graph.candidates(weights_name(0, 0))));
	// That incarnation was earlier: the node keeps its own.
	CHECK(restarted.roster.conflicting_incarnation() &&
		*restarted.roster.conflicting_incarnation() == (Incarnation{ 1, 5 }));
	PeerRecords peer_records(timing, restarted.config.link, layout.N);
	peer_records.incarnation = restarted.incarnation;
	CHECK(!peer_records.move_past_incarnation(*restarted.roster.conflicting_incarnation()) &&
		peer_records.incarnation == restarted.incarnation);
	// A node that never heard of it takes the entry too, so that the earlier one is replaced wherever it still is.
	CHECK(exchange_datagrams(node_c, node_b, 3) <= 3 && node_c.entry_count() == 1 &&
		node_c.roster.digest() == node_b.roster.digest());
}

// A node's storage was wiped and gave out an incarnation number again. Another node keeps an entry of a later
// incarnation. The node takes the number after that one, and its entry then stands.
TEST(roster_reports_a_later_incarnation_after_a_wipe)
{
	Endpoint node_a(1, Incarnation{ 3, 5 }), node_b(2, Incarnation{ 1, 6 });
	node_a.set_own(3);
	exchange_datagrams(node_a, node_b, 1);
	Endpoint wiped(1, Incarnation{ 0, 77 });
	wiped.set_own(1);
	// A node that heard the earlier process takes nothing of this one. Its echo tells the node
	// (PeerRecords::move_past_echoed_incarnation).
	exchange_datagrams(wiped, node_b, 2);
	CHECK(!wiped.lists_itself() && !wiped.roster.conflicting_incarnation() &&
		node_b.roster.find_entry(1)->incarnation == (Incarnation{ 3, 5 }));
	// One that never heard the node sends it the earlier entry, which stands for now.
	Endpoint node_c(3, Incarnation{ 1, 7 });
	exchange_datagrams(node_c, node_b, 2);
	exchange_datagrams(wiped, node_c, 3);
	CHECK(wiped.lists_itself() && node_c.roster.find_entry(1)->incarnation == (Incarnation{ 3, 5 }) &&
		node_c.placement.guest_shard_of(1) == 3);
	CHECK(wiped.roster.conflicting_incarnation() &&
		*wiped.roster.conflicting_incarnation() == (Incarnation{ 3, 5 }));
	PeerRecords peer_records(timing, wiped.config.link, layout.N);
	peer_records.incarnation = wiped.incarnation;
	CHECK(peer_records.move_past_incarnation(*wiped.roster.conflicting_incarnation()) &&
		peer_records.incarnation == (Incarnation{ 4, 77 }) &&
		!peer_records.move_past_incarnation(*wiped.roster.conflicting_incarnation()));
	wiped.incarnation = peer_records.incarnation;
	wiped.set_own(1);
	CHECK(exchange_datagrams(wiped, node_c, 4) <= 4);
	CHECK(node_c.roster.find_entry(1)->incarnation == (Incarnation{ 4, 77 }));
	CHECK(node_c.placement.guest_shard_of(1) == -1);
	CHECK(node_c.roster.digest() == wiped.roster.digest());
	CHECK(exchange_datagrams(wiped, node_b, 5) <= 4);
	CHECK(node_b.roster.find_entry(1)->incarnation == (Incarnation{ 4, 77 }));
	CHECK(node_b.placement.guest_shard_of(1) == -1);
	CHECK(node_b.roster.digest() == wiped.roster.digest());
}

// The earlier entry may also replace the new one for a while: a node took the new entry, then got the earlier one,
// which is of a later incarnation. The node hears of that, issues its own above it, and that one stands.
TEST(roster_outdoes_an_entry_from_before_a_wipe)
{
	Endpoint node_a(1, Incarnation{ 3, 5 }), node_b(2, Incarnation{ 1, 6 }), node_e(5, Incarnation{ 1, 8 });
	node_a.set_own(3, storing(0));
	exchange_datagrams(node_a, node_b, 1);
	Endpoint wiped(1, Incarnation{ 0, 77 });
	StorageDiff without_weights;
	without_weights.missing_weights = 1;
	wiped.set_own(1, without_weights);  // its storage no longer holds its shard's weights, and it says so
	exchange_datagrams(wiped, node_e, 2);
	CHECK(node_e.roster.find_entry(1)->incarnation == (Incarnation{ 0, 77 }) &&
		node_e.roster.find_entry(1)->storage_diff == without_weights &&
		node_e.placement.guest_shard_of(1) == -1);
	exchange_datagrams(node_e, node_b, 3);  // the earlier entry comes to node_e from node_b, which still keeps it
	CHECK(node_e.roster.find_entry(1)->incarnation == (Incarnation{ 3, 5 }) &&
		node_e.placement.guest_shard_of(1) == 3 &&
		node_e.placement.candidate_nodes(node_e.graph.candidates(weights_name(0, 0))).back() == 1);
	// a node that keeps the earlier entry does not take the new one
	CHECK(node_b.roster.find_entry(1)->incarnation == (Incarnation{ 3, 5 }));
	exchange_datagrams(wiped, node_e, 4);
	CHECK(wiped.roster.conflicting_incarnation() &&
		*wiped.roster.conflicting_incarnation() == (Incarnation{ 3, 5 }) &&
		node_e.roster.find_entry(1)->incarnation == (Incarnation{ 3, 5 }));
	// it takes its own entry from no one
	CHECK(wiped.roster.find_entry(1)->storage_diff == without_weights &&
		wiped.roster.find_entry(1)->incarnation == (Incarnation{ 0, 77 }));
	PeerRecords peer_records(timing, wiped.config.link, layout.N);
	peer_records.incarnation = wiped.incarnation;
	CHECK(peer_records.move_past_incarnation(*wiped.roster.conflicting_incarnation()));
	wiped.incarnation = peer_records.incarnation;
	wiped.set_own(1, without_weights);
	CHECK(exchange_datagrams(wiped, node_e, 5) <= 4);
	CHECK(*node_e.roster.find_entry(1) == *wiped.roster.find_entry(1));
	CHECK(node_e.roster.find_entry(1)->incarnation == (Incarnation{ 4, 77 }));
	CHECK(node_e.placement.guest_shard_of(1) == -1);
	CHECK(node_e.placement.candidate_nodes(node_e.graph.candidates(weights_name(0, 0))).back() != 1 &&
		exchange_datagrams(node_e, node_b, 6) <= 4 &&
		*node_b.roster.find_entry(1) == *wiped.roster.find_entry(1));
}

// An entry for this node, of its own incarnation, that differs from its own and is not earlier: the node issues its own
// above it, and takes nothing from it.
TEST(roster_outdoes_an_entry_of_its_own_incarnation)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 });
	node_a.set_own(3);
	Datagram datagram;
	datagram.sender = 0;
	datagram.stamp = Stamp{ Incarnation{ 1, 9 }, 1 };
	// the same version, saying something else
	datagram.roster_entries = { RosterEntry{ 1, Incarnation{ 1, 5 }, 1, 2, storing(0), {} } };
	node_a.hear(datagram, 1);
	CHECK(node_a.roster.find_entry(1)->version == 2 && node_a.roster.find_entry(1)->shard == 3 &&
		node_a.roster.find_entry(1)->storage_diff == StorageDiff{});
	datagram.stamp.time = 2;
	// higher versions
	datagram.roster_entries = { RosterEntry{ 1, Incarnation{ 1, 5 }, 7, 0, {}, {} },
		RosterEntry{ 1, Incarnation{ 1, 5 }, 4, 0, {}, {} } };
	node_a.hear(datagram, 2);
	CHECK(node_a.roster.find_entry(1)->version == 8 && node_a.roster.find_entry(1)->shard == 3);
	const uint64_t version_before = node_a.roster.version();
	datagram.stamp.time = 3;
	// an earlier one, and its own: nothing to do
	datagram.roster_entries = { RosterEntry{ 1, Incarnation{ 1, 5 }, 2, 0, {}, {} }, *node_a.roster.find_entry(1) };
	node_a.hear(datagram, 3);
	CHECK(node_a.roster.find_entry(1)->version == 8 && node_a.roster.version() == version_before);
	node_a.set_own(0);  // what it says next is above all of them
	CHECK(node_a.roster.find_entry(1)->version == 9 && exchange_datagrams(node_a, node_b, 4) <= 4 &&
		*node_b.roster.find_entry(1) == *node_a.roster.find_entry(1));
}

// A requester keeps no roster: a node sends it no entry, and takes none from it.
TEST(roster_ignores_a_requester)
{
	Endpoint node_a(1, Incarnation{ 1, 5 }), node_b(2, Incarnation{ 1, 6 }),
		requester_end(requester, Incarnation{});
	node_a.set_own(3);
	node_b.set_own(3);
	exchange_datagrams(node_a, node_b, 1);
	const uint64_t now = 100;
	CHECK(!node_a.hear(requester_end.make_datagram(1, now), now) &&
		node_a.make_datagram(requester, now).roster_entries.empty() &&
		!node_a.roster.still_owes_datagram(requester));
	Datagram datagram = requester_end.make_datagram(1, now + retry_interval);
	datagram.roster_entries = { RosterEntry{ 2, Incarnation{ 1, 6 }, 9, 0, {}, {} } };
	CHECK(!node_a.hear(datagram, now + retry_interval));
	CHECK(node_a.roster.find_entry(2));
	CHECK(node_a.roster.find_entry(2)->shard == 3);
	CHECK(node_a.roster.digest() == node_b.roster.digest());
}
