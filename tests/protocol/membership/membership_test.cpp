// Tests of Membership (protocol/membership/membership.h), and of how a node decides to leave its shard for a vacant
// one, which reads the membership (protocol/membership/vacant_shards.h).
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/membership/membership.h"
#include "protocol/membership/vacant_shards.h"
#include "tests/check.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

const Timing timing;

// Node `id` of `nodes`, on so many stages of one shard each.
struct World {
	const Layout layout;
	const GroupConfig config = make_config();
	const Env env;
	std::vector<int32_t> changed;
	Membership membership;
	const uint64_t retry_interval = timing.retry_interval(config.link).ns();
	World(int nodes, int32_t id, int stages = 1)
		: layout(make_block_layout(stages, 1, nodes, 1)),
		  env(id, layout, config, timing, 0, Duration{}),
		  membership(env, changed)
	{
	}
	GroupConfig make_config() const
	{
		GroupConfig group_config;
		group_config.model = ModelShape(layout.G);
		return group_config;
	}
	// The node answers the datagram with this stamp. Returns whether it is the gossip partner's answer.
	bool answers(int32_t node, uint64_t stamp, uint64_t now)
	{
		Datagram datagram;
		datagram.sender = node;
		datagram.stamp = Stamp{ Incarnation{ 1, static_cast<uint32_t>(node) + 1 }, at(now) };
		datagram.echo = Stamp{ membership.peer_records().incarnation(), at(stamp) };
		datagram.node_record.shard = layout.home_shard(node);
		datagram.liveness_ages = membership.liveness().make_liveness_ages(0, node, at(now));
		membership.record_datagram(datagram, at(now));
		return membership.finish_gossip(datagram);
	}
};

}  // namespace

// The order repeats, and a node that has timed out keeps its turn.
TEST(membership_gossips_with_every_other_node_in_turn)
{
	World world(9, 4);
	uint64_t now = timing.refresh_interval.ns();
	Datagram ask;
	ask.wants_answer = true;
	world.membership.stamp_and_record(2, ask, at(now));
	world.membership.stamp_and_record(7, ask, at(now));
	now += (timing.failure_timeout + timing.refresh_interval).ns();
	CHECK(world.membership.peer_records().has_timed_out(2, at(now)) &&
		world.membership.peer_records().has_timed_out(7, at(now)) &&
		!world.membership.peer_records().has_timed_out(3, at(now)));
	std::vector<int32_t> first, second;
	for (int k = 0; k < 8; k++) {
		first.push_back(world.membership.take_gossip_partner(at(now), true));
		now += timing.refresh_interval.ns();
	}
	for (int k = 0; k < 8; k++) {
		second.push_back(world.membership.take_gossip_partner(at(now), true));
		now += timing.refresh_interval.ns();
	}
	CHECK(std::set<int32_t>(first.begin(), first.end()) == (std::set<int32_t>{ 0, 1, 2, 3, 5, 6, 7, 8 }));
	CHECK(second == first && world.membership.peer_records().has_timed_out(2, at(now)) &&
		world.membership.peer_records().has_timed_out(7, at(now)));
	// Another node's order is its own, with every node but that one.
	World other(9, 5);
	std::vector<int32_t> other_order;
	for (int k = 0; k < 8; k++)
		other_order.push_back(other.membership.take_gossip_partner(
			at(now) + static_cast<uint64_t>(k) * timing.refresh_interval, true));
	CHECK(std::set<int32_t>(other_order.begin(), other_order.end()) ==
			(std::set<int32_t>{ 0, 1, 2, 3, 4, 6, 7, 8 }) &&
		other_order != first);
	// Two nodes: the other one, each interval. One node: none.
	World two(2, 1), one(1, 0);
	CHECK(two.membership.take_gossip_partner(at(now), true) == 0);
	CHECK(two.membership.take_gossip_partner(at(now) + timing.refresh_interval, true) == 0);
	CHECK(one.membership.take_gossip_partner(at(now), true) == -1);
	CHECK(one.membership.take_gossip_partner(at(now), false) == -1);
	for (int nodes = 2; nodes <= 40; nodes++)
		for (int32_t id : { 0, nodes / 2, nodes - 1 }) {
			World any(nodes, id);
			std::set<int32_t> partners;
			for (int k = 0; k < nodes - 1; k++)
				partners.insert(any.membership.take_gossip_partner(
					at(now) + static_cast<uint64_t>(k) * timing.refresh_interval, true));
			CHECK(static_cast<int>(partners.size()) == nodes - 1);
			CHECK(!partners.count(id));
			CHECK(*partners.begin() >= 0);
			CHECK(*partners.rbegin() < nodes);
		}
}

// After a partner that answered, the next is asked only when the next interval begins.
TEST(membership_asks_the_next_partner_when_one_does_not_answer)
{
	World world(9, 4);
	uint64_t now = (10 * timing.refresh_interval).ns();
	// none asked yet: the first comes when an interval begins
	CHECK(world.membership.take_gossip_partner(at(now), false) == -1);
	const int32_t first = world.membership.take_gossip_partner(at(now), true);
	world.membership.record_gossip_ask(at(now));
	CHECK(first >= 0 && world.membership.take_gossip_partner(at(now), false) == -1 &&
		world.membership.take_gossip_partner(at(now + world.retry_interval - 1), false) == -1);
	now += world.retry_interval;
	const int32_t second = world.membership.take_gossip_partner(at(now), false);
	world.membership.record_gossip_ask(at(now));
	CHECK(second >= 0 && second != first && world.membership.take_gossip_partner(at(now + 1), false) == -1);
	// That one answers: no other until an interval begins. Its answer finishes the gossip only once.
	CHECK(!world.answers(first, now, now + 1) && world.answers(second, now, now + world.retry_interval / 2) &&
		!world.answers(second, now, now + world.retry_interval / 2 + 1));
	CHECK(world.membership.take_gossip_partner(at(now + world.retry_interval), false) == -1 &&
		world.membership.take_gossip_partner(at(now + 3 * world.retry_interval), false) == -1);
	const int32_t third = world.membership.take_gossip_partner(at(now) + timing.refresh_interval, true);
	world.membership.record_gossip_ask(at(now) + timing.refresh_interval);
	CHECK(third >= 0 && third != second && third != first);
	// An echo of a stamp before the one that asked it is no answer.
	CHECK(!world.answers(third, now, now + timing.refresh_interval.ns() + 1));
	const int32_t fourth = world.membership.take_gossip_partner(
		at(now) + timing.refresh_interval + ns(world.retry_interval), false);
	CHECK(fourth >= 0 && fourth != third);
}

// Node 3 of six, all on shard 0. The word of a lower node counts however long ago it was given, while anyone knows that
// node alive. It does not count if that node said otherwise since, was heard in a later incarnation without an answer,
// or is elsewhere by the roster.
TEST(membership_lets_a_node_leave_on_a_lower_nodes_word)
{
	World world(6, 3);
	uint64_t now = (10 * timing.refresh_interval).ns();
	// echo: the stamp of this node that the datagram echoes (0: none).
	const auto says = [&](int32_t node, uint32_t incarnation, int32_t shard, uint64_t echo,
				  std::vector<uint8_t> ages = {}, std::vector<RosterEntry> entries = {}) {
		Datagram datagram;
		datagram.sender = node;
		datagram.stamp = Stamp{ Incarnation{ incarnation, static_cast<uint32_t>(node) + 1 }, at(now += 1000) };
		datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(echo) };
		datagram.node_record.shard = shard;
		datagram.liveness_ages = std::move(ages);
		datagram.roster_entries = std::move(entries);
		world.membership.record_datagram(datagram, at(now));
	};
	// node 5, once per refresh interval
	const auto hear_for = [&](uint64_t time, const std::vector<uint8_t> &ages) {
		for (const uint64_t until = now + time; now < until;) {
			now += timing.refresh_interval.ns();
			says(5, 1, 0, now, ages);
		}
	};
	const auto shard_peers = [&] { return find_shard_peers(world.env, world.membership, 0, at(0), at(now)); };
	const auto lowest = [&] { return shard_peers().lowest_alive_below_self; };
	const auto confirmed = [&] { return shard_peers().lowest_confirmed_below_self; };
	// By the roster all are on shard 0, and a node that has heard no one takes none as failed: node 0 is the
	// lowest, and none has given its word. A higher node's word does not count, nor does node 1's without an echo.
	CHECK(lowest() == 0 && confirmed() == -1 && shard_peers().has_other_copy_on_shard);
	says(5, 1, 0, now);
	says(1, 1, 0, 0);
	CHECK(lowest() == 0 && confirmed() == -1);
	says(1, 1, 0, now);
	CHECK(lowest() == 0 && confirmed() == 1);
	says(2, 1, 0, now);
	CHECK(confirmed() == 1);
	// Only node 5 is heard, for several timeouts. It knows node 1 alive, but neither 0 nor 2: node 1 is the lowest,
	// and its word stands. Once nobody knows node 1 alive, there is no lower node.
	hear_for((3 * timing.failure_timeout).ns(), { age_unknown, 1, age_unknown, 0, 0, 0 });
	CHECK(lowest() == 1 && confirmed() == 1);
	hear_for(timing.failure_timeout.ns(), { age_unknown, age_unknown, age_unknown, 0, 0, 0 });
	// nodes 4 and 5 are there, and store the weights
	CHECK(lowest() == -1 && confirmed() == -1 && shard_peers().has_other_copy_on_shard);
	// Known alive again through another node, it is back, and so is what it said last.
	says(5, 1, 0, now, { age_unknown, 0, age_unknown, 0, 0, 0 });
	CHECK(lowest() == 1 && confirmed() == 1);
	// It says it is on another shard, though the roster still has it here; then it is back on this one.
	says(1, 1, 1, now);
	CHECK(lowest() == 1 && confirmed() == -1);
	says(1, 1, 0, now);
	CHECK(confirmed() == 1);
	// It is heard in a later incarnation before it echoes anything; then it answers in that one.
	says(1, 1, 0, now);
	says(1, 2, 0, 0);
	CHECK(lowest() == 1 && confirmed() == -1);
	says(1, 2, 0, now);
	CHECK(confirmed() == 1);
	// Its roster entry has it on no shard: whatever it said, it is not here.
	says(5, 1, 0, now, {}, { RosterEntry{ 1, Incarnation{ 2, 2 }, 1, -1, {}, {} } });
	CHECK(lowest() == -1 && confirmed() == -1);
	// The storages of nodes 4 and 5 are wiped: the first copy is this node's to pull.
	StorageDiff emptied;
	emptied.missing_weights = 1;
	CHECK(!shard_peers().should_pull_first_copy());
	says(5, 1, 0, now, {},
		{ RosterEntry{ 4, Incarnation{ 2, 5 }, 1, 0, emptied, {} },
			RosterEntry{ 5, Incarnation{ 2, 6 }, 1, 0, emptied, {} } });
	CHECK(!shard_peers().has_other_copy_on_shard && shard_peers().should_pull_first_copy());
}

// Five nodes on two shards (0, 2 and 4; 1 and 3), seen by node 2. While each shard has a node it is matched to none.
// With nodes 1 and 3 failed, either it or node 4 is matched to shard 1, as match_spare_nodes says. With node 4 on no
// shard, it is node 2.
TEST(membership_moves_a_matched_node_only_on_a_word_since_the_match)
{
	World world(5, 2, 2);
	uint64_t now = (10 * timing.refresh_interval).ns();
	const auto says = [&](std::vector<uint8_t> ages, std::vector<RosterEntry> entries = {}) {  // node 0
		Datagram datagram;
		datagram.sender = 0;
		datagram.stamp = Stamp{ Incarnation{ 1, 1 }, at(now += 1000) };
		datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(now - 1) };
		datagram.node_record.shard = 0;
		datagram.liveness_ages = std::move(ages);
		datagram.roster_entries = std::move(entries);
		world.membership.record_datagram(datagram, at(now));
	};
	const auto hear_for = [&](uint64_t time, const std::vector<uint8_t> &ages) {  // once per refresh interval
		for (const uint64_t until = now + time; now < until;) {
			now += timing.refresh_interval.ns();
			says(ages);
		}
	};
	const auto matched_shard = [&] { return find_matched_shard(world.env, world.membership, at(now)); };
	VacancyMatch last_match;
	const auto decide = [&](int32_t shard) {
		const MoveDecision decided = decide_move(world.env, world.membership, shard, last_match, at(now));
		last_match = decided.match;
		return decided;
	};
	CHECK(matched_shard() == -1);
	CHECK(decide(0).shard_to_move_to == -1);
	CHECK(decide(0).node_to_confirm == -1);
	CHECK(decide(0).shard_peers.lowest_alive_below_self == 0);
	hear_for((2 * timing.failure_timeout).ns(), { 0, age_unknown, 0, 0, 0 });
	CHECK(matched_shard() == -1);  // node 3 is still on shard 1
	hear_for((2 * timing.failure_timeout).ns(), { 0, age_unknown, 0, age_unknown, 0 });
	IndexedVector<NodePlace> placed(5);
	placed[0].shard = placed[2].shard = placed[4].shard = 0;
	CHECK((matched_shard() == 1) == (match_spare_nodes(world.layout, placed)[1] == 2));
	says({ 0, age_unknown, 0, age_unknown, 0 }, { RosterEntry{ 4, Incarnation{ 1, 5 }, 1, -1, {}, {} } });
	CHECK(matched_shard() == 1);
	// What node 0, the lowest on the shard, said before the match does not count: it might have stopped together
	// with nodes 1 and 3.
	Datagram sent;
	world.membership.stamp_and_record(0, sent, at(now));  // its last stamp before it is matched
	const MoveDecision unconfirmed = decide(0);
	CHECK(unconfirmed.shard_peers.lowest_alive_below_self == 0);
	CHECK(unconfirmed.shard_peers.lowest_confirmed_below_self == -1);
	CHECK(unconfirmed.shard_to_move_to == -1);
	CHECK(unconfirmed.node_to_confirm == 0);
	CHECK(last_match.matched_shard == 1 &&
		last_match.matched_at_stamp == world.membership.peer_records().last_stamp());
	const uint64_t since = last_match.matched_at_stamp.ns();
	// Node 0 answers what was sent just before the match, echoing exactly that stamp: that is still no word to
	// leave on.
	const auto says_echoing = [&](uint64_t echo) {
		Datagram datagram;
		datagram.sender = 0;
		datagram.stamp = Stamp{ Incarnation{ 1, 1 }, at(now += 1000) };
		datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(echo) };
		datagram.node_record.shard = 0;
		datagram.liveness_ages = { 0, age_unknown, 0, age_unknown, 0 };
		world.membership.record_datagram(datagram, at(now));
	};
	says_echoing(since);
	const MoveDecision echo_too_early = decide(0);
	CHECK(echo_too_early.shard_peers.lowest_confirmed_below_self == -1);
	CHECK(echo_too_early.shard_to_move_to == -1);
	CHECK(echo_too_early.node_to_confirm == 0);
	CHECK(last_match.matched_shard == 1);
	CHECK(last_match.matched_at_stamp == at(since));
	// It was matched to another shard before: the match begins anew, with its own stamp.
	const MoveDecision other_match = decide_move(world.env, world.membership, 0, VacancyMatch{ 0, at(5) }, at(now));
	CHECK(other_match.shard_to_move_to == -1);
	CHECK(other_match.node_to_confirm == 0);
	CHECK(other_match.match.matched_shard == 1);
	CHECK(other_match.match.matched_at_stamp == world.membership.peer_records().last_stamp());
	// Node 0 answers what was sent since: the node goes. The match is still the same one.
	says_echoing(world.membership.stamp_and_record(0, sent, at(now)).ns());
	const MoveDecision confirmed = decide(0);
	CHECK(confirmed.shard_peers.lowest_alive_below_self == 0);
	CHECK(confirmed.shard_peers.lowest_confirmed_below_self == 0);
	CHECK(confirmed.shard_to_move_to == 1);
	CHECK(confirmed.node_to_confirm == -1);
	CHECK(last_match.matched_shard == 1);
	CHECK(last_match.matched_at_stamp == at(since));
	// On no shard, it has none to leave.
	const MoveDecision off_shard = decide_move(world.env, world.membership, -1, VacancyMatch{}, at(now));
	CHECK(off_shard.shard_to_move_to == -1);
	CHECK(off_shard.node_to_confirm == -1);
	CHECK(off_shard.shard_peers.lowest_alive_below_self == -1);
	CHECK(off_shard.match.matched_shard == -1);
	// Node 0 says it is on another shard, though the roster still has it here: there is no word of it to leave on.
	// Node 2 asks it, and stays.
	Datagram datagram;
	datagram.sender = 0;
	datagram.stamp = Stamp{ Incarnation{ 1, 1 }, at(now += 1000) };
	datagram.echo = Stamp{ world.membership.peer_records().incarnation(), at(now - 1) };
	datagram.node_record.shard = 1;
	datagram.liveness_ages = { 0, age_unknown, 0, age_unknown, 0 };
	world.membership.record_datagram(datagram, at(now));
	const MoveDecision elsewhere = decide(0);
	CHECK(matched_shard() == 1);
	CHECK(elsewhere.shard_peers.lowest_alive_below_self == 0);
	CHECK(elsewhere.shard_peers.lowest_confirmed_below_self == -1);
	CHECK(elsewhere.shard_to_move_to == -1);
	CHECK(elsewhere.node_to_confirm == 0);
}

// The two differ for a node that has failed since take_changed_nodes, and for one that has come back since. A node that
// hears no one judges no one.
TEST(membership_finds_where_placement_and_liveness_differ)
{
	World world(4, 1);
	uint64_t now = timing.refresh_interval.ns();
	const auto hear_from = [&](const std::set<int32_t> &nodes) {
		for (int32_t node : nodes)
			world.answers(node, now, now);
	};
	CHECK(world.membership.find_liveness_mismatch(at(now)) == no_node);
	hear_from({ 0, 2, 3 });
	world.membership.take_changed_nodes(at(now));
	CHECK(world.membership.find_liveness_mismatch(at(now)) == no_node);
	const uint64_t heard_last = now;
	while (at(now) <= at(heard_last) + timing.failure_timeout) {  // node 3 says nothing more
		now += timing.refresh_interval.ns();
		hear_from({ 0, 2 });
	}
	// failed by the liveness, not yet by the placement
	CHECK(world.membership.liveness().is_failed(3, at(now)) &&
		world.membership.find_liveness_mismatch(at(now)) == 3);
	world.membership.take_changed_nodes(at(now));
	CHECK(world.membership.placement().is_failed(3) && world.membership.find_liveness_mismatch(at(now)) == no_node);
	now += timing.failure_timeout.ns();  // no one is heard: the placement keeps node 3 as failed, the liveness
					     // judges no one
	CHECK(!world.membership.liveness().is_connected(at(now)) && world.membership.placement().is_failed(3) &&
		world.membership.find_liveness_mismatch(at(now)) == no_node);
	// back by the liveness, still failed by the placement
	hear_from({ 0, 2, 3 });
	CHECK(!world.membership.liveness().is_failed(3, at(now)) &&
		world.membership.find_liveness_mismatch(at(now)) == 3);
	world.membership.take_changed_nodes(at(now));
	CHECK(!world.membership.placement().is_failed(3) &&
		world.membership.find_liveness_mismatch(at(now)) == no_node);
}

// The stamps grow even if the clock stood still or went back. A datagram that wants an answer is recorded as an ask
// with its stamp.
TEST(membership_stamps_every_datagram_later_than_the_last)
{
	World world(4, 0);
	const Incarnation incarnation{ 3, 77 };
	world.membership.start_process(at(50), incarnation);
	Datagram datagram;
	CHECK(world.membership.stamp_and_record(2, datagram, at(100)) == at(100) &&
		datagram.stamp == (Stamp{ incarnation, at(100) }));
	CHECK(world.membership.stamp_and_record(2, datagram, at(100)) == at(101) &&
		datagram.stamp == (Stamp{ incarnation, at(101) }));
	CHECK(world.membership.stamp_and_record(3, datagram, at(60)) == at(102));
	CHECK(world.membership.stamp_and_record(3, datagram, at(500)) == at(500) && datagram.stamp.time == at(500));
	const PeerRecords &peer_records = world.membership.peer_records();
	CHECK(peer_records.records().count(2) == 0);  // none of them wanted an answer
	datagram.wants_answer = true;
	const uint64_t asked = (world.membership.stamp_and_record(2, datagram, at(500))).ns();
	CHECK(asked == 501 && peer_records.records().at(2).ask.unanswered_since == at(501) &&
		peer_records.records().at(2).ask.last_stamp == at(501));
	CHECK(world.membership.stamp_and_record(2, datagram, at(900)) == at(900) &&
		peer_records.records().at(2).ask.unanswered_since == at(501) &&
		peer_records.records().at(2).ask.last_stamp == at(900));
}
