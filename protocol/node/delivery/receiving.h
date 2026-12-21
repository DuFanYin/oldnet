// What a request's values are getting here (Receiving): the values this node takes and the checkpoints and KV caches
// it is given, as they come in pieces; the pull of each one's pieces from one node at a time; in the wait, the node
// asked for each; when something of each last came. Delivery's: each part goes by its own life, and as the core
// lets a value go (its values: ValueStore) what comes of it goes too, told by the core's loop (Node) in the same
// change. It sends, logs and counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <tuple>

#include "protocol/completed_checkpoint.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/pieces.h"
#include "protocol/relay.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

// a value whose pieces are pulled: from one node at a time (the first of NodeContext::ask_order), the node, when, the
// pieces missing then, whether it was pulled from that node once more (nothing of it had come), and the nodes pulled
// from before that gave none
struct PiecePull {
	int node = -1;
	uint64_t t = 0;
	int missing = 0;
	bool again = false;
	bool round = false;	// pulled by piece from every node that can have it, none of it coming since: asked about as
				// a value of which nothing came (Pulling::ask), its lost value judged alike
	std::set<int> tried;
};

class Receiving {
public:
	// ---- what comes in pieces: the values it takes and the checkpoints and KV caches it is given, from the first
	// piece until it is whole or no longer taken. What came is the evidence that a piece is missing (IncomingValue::passed,
	// missing; with what came after it from its senders: Pushes::missed) and that a node has the value (its pieces
	// came from it: IncomingValue::from); a checkpoint's or a KV cache's pieces are asked a window at a time
	// (IncomingValue::BulkPull; BulkPacing::ask_pieces).

	// what came of value n in pieces (nullptr: none)
	const IncomingValue *incoming_of(const ValueName &n) const
	{
		auto it = incoming_.find(n);
		return it != incoming_.end() ? &it->second : nullptr;
	}
	bool incoming(const ValueName &n) const { return incoming_.count(n) > 0; }
	// the values coming, in the names' order: each (name, what came of it)
	const std::map<ValueName, IncomingValue> &all_incoming() const { return incoming_; }
	bool none_incoming() const { return incoming_.empty(); }
	// A piece of value n, or of a checkpoint or a KV cache, came (m.h.part != 0), from from.src: put together with
	// those that came. A checkpoint's or a KV cache's pieces are of one node's copy: of another's they are not taken; the
	// first is its giver's burst, the rest asked the way it came. Its first piece said until when the rest would have
	// left its sender (in flight: until). Whole: m holds the whole value, and what came of it goes.
	struct PieceCame {
		enum class Outcome {
			other_copy,	// a checkpoint's or a KV cache's piece of another node's copy: not taken
			wrong,		// a piece that does not fit (IncomingValue::PieceOutcome::wrong)
			again,		// one it had
			added,		// one it lacked
			whole,		// its last missing one: m is the whole value
		} outcome;
		bool newly_missing = false;	// of a value (AGAIN, NEW): pieces it now knows missing, or its parity came with
						// pieces lost (they waited for it): pulled at once
		uint64_t trip = 0;		// of a checkpoint or a KV cache (NEW): the trip it times (IncomingValue::came)
	};
	PieceCame piece(const ValueName &n, Msg &m, const ReturnPath &from, uint64_t now, const Link &link);
	// A checkpoint's or a KV cache's first piece tells its taker how many it has; a value whose pieces and giver the taker
	// knows before any of it comes (a shard's range: ShardPulling) is begun with none of it asked, so that its pieces are
	// asked from the first at the taker's pace (BulkPacing::ask_pieces), and no burst is waited for
	void expect(const ValueName &n, int pieces, int src, uint64_t now);
	// what came of n in pieces goes (its pull stays, while the wait may pull it again: pieces_dropped)
	void drop_incoming(const ValueName &n) { incoming_.erase(n); }
	// its giver said the pieces of n asked wait on its link up until t (of n coming from src)
	void source_told(const ValueName &n, int src, uint64_t t);
	// up to k pieces of checkpoint or KV cache n to ask now (IncomingValue::ask)
	PullItem ask_pieces(const ValueName &n, int k, uint64_t now, int &asked_again, size_t span)
	{
		return incoming_.at(n).ask(n, k, now, asked_again, span);
	}
	// nothing came of n for a while: every piece asked and not come is missing (IncomingValue::all_missing)
	void all_missing(const ValueName &n) { incoming_.at(n).all_missing(); }

	// ---- as the core lets values go, what comes of them goes (Node, in the same change)

	// every value's (a new attempt, or the request over), but the checkpoints': they go by themselves (drop_checkpoints)
	void drop_values();
	// Retain: of the values that go with the KV cache, those of the steps up to done (the step this node works from:
	// ValueStore::drop_outside_retention)
	void drop_behind(int32_t done, const ValueRoles &r);
	// on a node of a stage before the last, the head's input of the steps up to top, the last stage's (ValueStore::drop_head_values)
	void drop_head_inputs(int32_t last_stage_progress, const ValueRoles &r);
	// the checkpoints of the steps the request no longer keeps
	void drop_checkpoints(const CheckpointRetention &kept);
	// all-reduce `allreduce` of step `step` has its sum here: its partial sums and sums (ValueStore::allreduce_done)
	void allreduce_done(int32_t step, uint32_t allreduce);

	// ---- how the wait pulls each value (ValueWait: what it waits for, and since when)

	// the pull of the pieces of value t (as pulled: PullTiming::pulled_as; nullptr: none)
	const PiecePull *piece_pull(const ValueName &t) const
	{
		auto it = pulls.find(t);
		return it != pulls.end() ? &it->second : nullptr;
	}
	// a value of group grp (ValueRoles::group) coming from node x answers this node's ask: x was asked for it (PullMode::ask)
	// or pulled its pieces
	bool answers_ask(const ValueName &grp, int x, const ValueRoles &r) const;
	// the node asked for value grp (an all-reduce's partial sums: their group) in this wait (-1: none)
	int asked_of(const ValueName &grp) const
	{
		auto it = asked_of_.find(grp);
		return it != asked_of_.end() ? it->second : -1;
	}
	// when something of group grp last came (none: not lately)
	std::optional<uint64_t> last_in(const ValueName &grp) const
	{
		auto it = last_in_.find(grp);
		return it != last_in_.end() ? std::optional<uint64_t>(it->second) : std::nullopt;
	}

	// a value of group grp (ValueRoles::group), or a piece of it, came now
	void came_of(const ValueName &grp, uint64_t now) { last_in_[grp] = now; }
	// of the nodes asked about value grp, x is asked for it (PullMode::ask)
	void ask_for(const ValueName &grp, int x) { asked_of_[grp] = x; }
	// The last pull of value t's pieces (from PiecePull::node) has had its time, with `missing` of its pieces missing
	// now (INT32_MAX: none came) and came_from_it whether pieces came from that node: true when it is pulled from that
	// node once more (ValueWait's reasons)
	bool last_pull_over(const ValueName &t, int missing, bool came_from_it);
	// every node that can have value t was pulled from: from the first again, and asked about as of everyone
	void round_done(const ValueName &t);
	// value t's pieces are pulled from node x now, `missing` of them missing (again: from that node once more)
	void pulling_from(const ValueName &t, int x, bool again, int missing, uint64_t now);
	// value t was asked of node x, of those that hold it (BulkPulling::checkpoint_asked)
	void tried(const ValueName &t, int x) { pulls[t].tried.insert(x); }
	// the pieces of value t that came went: its pull with them
	void pieces_dropped(const ValueName &t) { pulls.erase(t); }
	// What the wait learned goes, as what it waits for changed (now): the node asked for each; the pulls of what is not
	// coming; when a value came, after missing_timeout_ms
	void wait_changed(uint64_t now, const Settings &set);

private:
	std::map<ValueName, IncomingValue> incoming_;	// by name: what came of each value coming in pieces
	// drop_behind and drop_head_inputs drop nothing more while what they look at is as it was: the step, the shard, and
	// the values come in since (adds)
	using Looked = std::tuple<int32_t, int32_t, uint64_t>;
	uint64_t adds = 0;
	std::optional<Looked> behind_looked, head_looked;
	std::map<ValueName, PiecePull> pulls;		// ... the pull of its pieces
	std::map<ValueName, int> asked_of_;		// ... of a group, the node asked for it in this wait
	std::map<ValueName, uint64_t> last_in_;		// ... of a group, when something of it last came
};

}	// namespace protocol
