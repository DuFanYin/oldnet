// Placement: which shard each node is on and what it stores beyond the layout, as the roster's entries say, and which
// nodes are taken as gone. Derived from these: a shard's nodes, each asker's counterpart, the order a value's
// candidates are tried in. A cache of the roster and of who is gone: whoever writes one updates it in the same call.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"

namespace protocol {

class Placement {
public:
	explicit Placement(const Graph &graph);	// every node on its home, storing what the layout says, none gone
	const Graph &graph;
	const Layout &layout;

	// Replaces what node x last said: the shard it is on (-1: none), the shards it left but still holds values of,
	// the shards whose weights it stores beyond the layout. Returns whether any table changed.
	bool said(int32_t x, int32_t shard, const std::vector<int32_t> &left, const std::vector<int32_t> &stored);
	uint64_t changes() const { return changes_; }	// version: one more each time said() changed a table
	// A gone node keeps its place on its shard's list and has none in the pairing (counterpart).
	void gone(int32_t x, bool is);
	bool is_gone(int32_t x) const { return gone_[(size_t)x]; }

	// The shard x is on while that is not its home (-1: it is on its home, or on none).
	int32_t guest_on(int32_t x) const { return layout.is_node(x) ? std::max(guest_on_[(size_t)x], -1) : -1; }
	// Whether x is on shard q by what it said.
	bool on(int32_t x, int32_t q) const
	{
		return layout.is_node(x) && q >= 0 && (guest_on_[(size_t)x] >= 0 ? guest_on_[(size_t)x] == q : guest_on_[(size_t)x] == -1 && layout.home(x) == q);
	}
	// Whether shard q's list has x. A node stays on its home's list while it is a guest elsewhere or on no shard.
	bool listed_on(int32_t x, int32_t q) const { return layout.is_node(x) && q >= 0 && (layout.home(x) == q || guest_on_[(size_t)x] == q); }
	// Shard q's list: the nodes whose home it is, by id, then its guests, by id.
	std::vector<int32_t> nodes_on(int32_t q) const;
	// The lists of stage g's shards, in shard order. A node whose home is one shard of the stage and that is a
	// guest of another appears twice.
	std::vector<int32_t> nodes_of_stage(int g) const;
	// How many entries of nodes_of_stage(g) precede shard q's list (q one past the stage's last shard: all of
	// them).
	uint32_t listed_before(int g, int32_t q) const;
	// Where shard q's list has x, or would have it: a node whose home it is, among those; any other, among its guests
	// by what each said, past them. (A node's own tables have it at its home wherever it is: so it finds its place
	// among the guests of the shard it came to, and each of them a place of its own.)
	uint32_t listed_at(int32_t q, int32_t x) const;

	// Counterpart: the node that `asker`, on `shard`, asks first for value n, among the nodes that make it alike.
	// Both shards' present nodes (on the shard by what each said, and not gone) are taken in list order; the asker
	// at index k is paired with the maker at index k modulo the number of makers, the asker itself not counted as a
	// maker. Askers that agree on who is present compute the same pairing without a word between them, so each
	// maker's uplink serves one asker before any serves two; where they disagree, a value is asked of a second-best
	// node and still arrives. The asker's index is the one list order gives it even while its own tables do not
	// have it on `shard` (Roster::put).
	// -1: none (a stored value, a whole sum, a value the asker's own shard makes, or no maker present).
	// whoever: gone nodes count as present.
	int32_t counterpart(const Name &n, int32_t shard, int32_t asker, bool whoever = false) const;

	// ---- The order a value's candidates (Graph::candidates) are tried in.
	// A place is a sort key: which run of shards (made, then taken), the shard, how the node is listed there (by
	// home, as a guest, as one that left), the node. A node on several of the lists has one place, the smallest. No
	// list of candidates is kept; they are visited with a cursor, so visiting one costs the same however many there
	// are.
	std::optional<uint64_t> place(const Candidates &c, int32_t x) const;	// nullopt: x is not a candidate
	std::vector<uint64_t> places(const Candidates &c) const;		// every candidate's, ascending
	std::vector<int32_t> list(const Candidates &c) const;			// ... as nodes
	static int32_t at(uint64_t place) { return (int32_t)(uint32_t)place; }	// the node of a place
	// The smallest place >= start (nullopt: none). The successor of place p is from(c, p + 1).
	std::optional<uint64_t> from(const Candidates &c, uint64_t start) const;
	// Cursor of one round through the candidates: from a starting place to the last, then from the first up to the
	// start.
	struct Turn {
		bool begun = false, round = false;	// round: it wrapped past the last
		uint64_t from = 0, next = 0;
		bool operator==(const Turn &) const = default;
	};
	// Returns the next node of the round and advances t (nullopt: the round is complete). A turn not begun starts
	// at `begin`.
	std::optional<int32_t> next(const Candidates &c, Turn &t, uint64_t begin) const;
	// Where the asker with index `turn` among its like starts its round, so that different askers start at
	// different candidates. Not necessarily a candidate's place: the round starts at the first place from it.
	uint64_t spread(const Candidates &c, uint32_t turn) const;

	// Memory budget (Node::held_most), bytes per node: guest_on_, gone_, and its indexes in on_, there_ and
	// guests_of_stage_ (five int32); the headers of its two per-shard lists; its set nodes in guests_, left_ and
	// stored_ (48 each); the headers of left_of_ and stored_of_ with one shard each. Sized for a node that said one
	// shard of each kind; one that says more takes more.
	static constexpr uint64_t node_held = 3 * 48 + 5 * 4 + 2 * 24 + 2 * (24 + 4);
	static uint64_t held_most(const Layout &l) { return (uint64_t)l.N * node_held; }

private:
	// By shard: its guests; the nodes that left it and still hold values made there; the nodes storing its weights
	// beyond the layout.
	std::map<int32_t, std::set<int32_t>> guests_, left_, stored_;
	// by node: the shard it is a guest of (-1: none, on its home; -2: on no shard)
	std::vector<int32_t> guest_on_;
	std::vector<char> gone_;				// by node
	std::vector<std::vector<int32_t>> left_of_, stored_of_;	// by node: the same as left_ and stored_, ascending
	uint64_t changes_ = 0;
	// By shard, in list order: the nodes on it by what each said; those of them not gone.
	std::vector<std::vector<int32_t>> on_, there_;
	// by stage: the shard of each guest of one of its shards, ascending
	std::vector<std::vector<int32_t>> guests_of_stage_;
	// by stage: the nodes storing its tables by the layout, ascending
	std::vector<std::vector<int32_t>> with_tables_;
	// Position of x in `of`, a list of shard q in list order.
	std::vector<int32_t>::const_iterator place_on(const std::vector<int32_t> &of, int32_t q, int32_t x) const;
	void set_listed(std::vector<int32_t> &of, int32_t q, int32_t x, bool in);
	// < 0: on none
	int32_t shard_of(int32_t x) const { return guest_on_[(size_t)x] == -1 ? layout.home(x) : guest_on_[(size_t)x]; }
};

}	// namespace protocol
