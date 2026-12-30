// Where each node is and what it stores beyond the layout, as the roster says, and which nodes have failed, as
// Membership::take_changed_nodes last found. From these it gives a shard's nodes, each asker's counterpart, and the
// order in which a value's candidates are tried.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/memory.h"
#include "protocol/base/names.h"

namespace protocol {

struct CandidateListId;

class Placement {
public:
	// Every node starts on its home shard, storing what the layout says, and not failed.
	explicit Placement(const Graph &graph);
	const Graph &graph() const { return graph_; }
	const Layout &layout() const { return layout_; }

	// ---- where each node is
	// Replaces what a node said before: the shard it is on (no_shard: none), the shards it left but still holds
	// values of, and the shards whose weights it stores beyond the layout. Returns whether anything changed.
	bool update_node(int32_t node, int32_t shard, const std::vector<int32_t> &former_shards,
		const std::vector<int32_t> &extra_shards);
	// A failed node stays on its shard's list (listed_nodes) but is left out of the pairing (counterpart).
	void set_failed(int32_t node, bool has_failed);
	bool is_failed(int32_t node) const { return failed_[node]; }

	// The shard a node is on, if that is not its home (no_shard: it is at home, or on none).
	int32_t guest_shard_of(int32_t node) const;
	// Whether the node is on the shard, by what it said.
	bool is_on_shard(int32_t node, int32_t shard) const
	{
		return layout_.is_node(node) && shard != no_shard && current_shard_[node] == shard;
	}
	bool is_on_stage(int32_t node, int32_t stage) const
	{
		return layout_.is_node(node) && current_shard_[node] != no_shard &&
			layout_.stage(current_shard_[node]) == stage;
	}
	// Whether listed_nodes(shard) has the node. A node stays on its home's list wherever it is.
	bool is_listed_on(int32_t node, int32_t shard) const
	{
		return is_on_shard(node, shard) || (layout_.is_node(node) && layout_.home_shard(node) == shard);
	}
	// A shard's list: the nodes whose home it is, by id, then its guests (nodes with another home), by id.
	std::vector<int32_t> listed_nodes(int32_t shard) const;
	// How many entries the lists of the stage's shards before this one have together (one past the stage's last
	// shard: the whole stage's). A node that is at home on one shard of the stage and a guest on another counts
	// twice.
	uint32_t count_listed_before(int32_t stage, int32_t shard) const;
	// The node's position on a shard's list, or the position it would have there. A node's own placement always has
	// it at its home (Roster::put_entry). On another shard it still finds its position among the guests this way.
	uint32_t position_in_listed_nodes(int32_t shard, int32_t node) const;

	// Which nodes count as present in the pairing.
	enum class Present : uint8_t { alive, alive_and_failed };
	// The counterpart: the node that `asker`, on `shard`, asks first for a value, among the nodes that produce it
	// alike. The present nodes of the two shards are taken in list order, and the asker at index k is paired with
	// the producer at index k modulo their number. So each producer serves one asker before any serves two. Askers
	// that agree on who is present agree on the pairing without a message.
	//
	// An asker is never its own counterpart, and it need not be on `shard` by this placement. no_node: there is
	// none (a stored value, a whole sum, a value the asker's own shard produces, or no producer present).
	int32_t counterpart(
		const ValueName &name, int32_t shard, int32_t asker, Present present = Present::alive) const;
	// Whether the pairing gives the asker its counterpart for itself: its index among its shard's present nodes is
	// below the producers' number, so it is the first of its shard paired with that producer, and with as many
	// nodes on every shard as on the fullest the only one. The askers beyond that number share the producers of
	// those. Each producer then has one such asker a shard, whatever nodes are lost: these, a node a shard, ask
	// only one another. False where there is no counterpart.
	bool is_paired_first(const ValueName &name, int32_t shard, int32_t asker) const;
	// Whether `counts` holds for a failed node that the pairing for the value leaves out: one on the list of
	// `shard` or of the shard that produces the value for it.
	template <class Counts>
	bool is_any_left_out_of_pairing(const ValueName &name, int32_t shard, Counts counts) const
	{
		const auto has_one = [&](int32_t listed_shard) {
			return listed_shard != no_shard &&
				std::ranges::any_of(nodes_on_[listed_shard],
					[&](int32_t node) { return failed_[node] && counts(node); });
		};
		return has_one(shard) || has_one(graph_.producer_shard_for(name, shard));
	}

	// ---- the order a value's candidates (Graph::candidates) are tried in
	// The candidates are on a few lists, tried one after another. The shards that produce the value come first,
	// then those that take it, then the requester. Within a shard come the nodes whose home it is, then its guests,
	// then the nodes that left it. For a shard's weights, the nodes that store them by the layout come first, and
	// those that store them beyond the layout last. A candidate's key is its position in that order, as one number:
	// a larger key comes later. A node on several lists has one key, for the first of them.
	//
	// A failed node is left out of the order of a stored value (weights, tables, table rows) until it is heard
	// again: askers count their places among the nodes that are there, as the pairing does (counterpart). It has a
	// key all the same. In the order of a value that nodes produce it stays, and the round passes over it
	// (Holders::next_candidate).
	//
	// No list of all candidates is kept, so visiting the next one costs about the same however many there are, and
	// however many of them have failed.
	//
	// nullopt: it is no candidate.
	std::optional<uint64_t> candidate_key(const Candidates &candidates, int32_t node) const;
	std::vector<int32_t> candidate_nodes(const Candidates &candidates) const;  // all of them, in that order
	static int32_t node_of_key(uint64_t key) { return static_cast<int32_t>(static_cast<uint32_t>(key)); }
	// The smallest key >= start (nullopt: none). After key k comes next_key_from(candidates, k + 1).
	std::optional<uint64_t> next_key_from(const Candidates &candidates, uint64_t start) const;
	// One round through the candidates: from a start key to the last, then from the first up to the start.
	struct CandidateCursor {
		bool is_started = false, has_wrapped = false;  // has_wrapped: it has passed the last candidate
		uint64_t start = 0, next_key = 0;
		bool operator==(const CandidateCursor &) const = default;
	};
	// Returns the next node of the round and advances the cursor (nullopt: the round is done). A cursor not
	// started yet starts at `start_key`.
	std::optional<int32_t> advance_cursor(
		const Candidates &candidates, CandidateCursor &cursor, uint64_t start_key) const;
	// Where an asker is among its stage's nodes: on which of the stage's shards it is listed, where on that shard's
	// list (position_in_listed_nodes), and where in the stage's lists taken one after another (count_listed_before
	// its shard, and its position on the shard's).
	struct AskerPlace {
		uint32_t shard_in_stage = 0, position_in_shard = 0, position_in_stage = 0;
	};
	// The node, among those at home on `shards`, that an asker starts at. It is on the shard as far into `shards`
	// as the asker's shard is into its stage, and as far into that shard's home nodes as the asker is into its own
	// shard's list, each counted round again where there are fewer. From there it is `places_after` home nodes on:
	// shard by shard, each shard's by id, and round again. So askers of one shard start on one shard, at different
	// nodes while it has as many, and no shard gets the askers of two while the stages have as many shards. There
	// must be at least one shard.
	int32_t home_node_at(ShardSpan shards, const AskerPlace &asker, uint32_t places_after) const;
	// Where an asker starts its round, which spreads the askers over the candidates: at home_node_at, or for a
	// stored value at the node `places_after` its position in the stage among the nodes that store it by the
	// layout and have not failed, counted round again. It need not be a candidate's key: the round starts at the
	// first key from it on.
	uint64_t start_key_for(const Candidates &candidates, const AskerPlace &asker, uint32_t places_after) const;

	// Memory budget, as it is expected: each node with one shard it left and one it stores beyond the layout, both
	// listed by node and by shard. A node with more takes more; how many shards it stores beyond the layout has no
	// bound but its storage.
	static uint64_t expected_memory_bytes(const Layout &layout)
	{
		using Nodes = std::set<int32_t>;
		// in nodes_on_, alive_nodes_, guest_shards_of_stage_, present_table_nodes_ and present_storing_
		const uint64_t listed = 5 * growth * sizeof(int32_t);
		const uint64_t node = sizeof(int32_t) + sizeof(char) + 2 * sizeof(std::vector<int32_t>) + listed +
			3 * tree_entry_bytes<Nodes::value_type> + 2 * allocated_bytes(sizeof(int32_t));
		const uint64_t shard =
			3 * tree_entry_bytes<decltype(guests_)::value_type> + 2 * sizeof(std::vector<int32_t>);
		const uint64_t stage = 2 * sizeof(std::vector<int32_t>);
		return static_cast<uint64_t>(layout.N) * node + static_cast<uint64_t>(layout.S) * shard +
			static_cast<uint64_t>(layout.G) * stage;
	}

private:
	const Graph &graph_;
	const Layout &layout_;
	bool move_to(int32_t node, int32_t shard);
	void enter_shard(int32_t node, int32_t shard);
	void leave_shard(int32_t node, int32_t shard);
	void add_listed(std::vector<int32_t> &list, int32_t shard, int32_t node);
	void remove_listed(std::vector<int32_t> &list, int32_t shard, int32_t node);
	size_t index_among_present(const std::vector<int32_t> &list, int32_t shard, int32_t node) const;
	CandidateListId first_list(const Candidates &candidates, int32_t node) const;
	int32_t node_after(const CandidateListId &list, int32_t node) const;
	// The nodes that store a shard's weights by the layout and have not failed, ascending.
	const std::vector<int32_t> &present_storing(int32_t shard) const;

	IndexedVector<int32_t> current_shard_;               // by node: the shard it is on (no_shard: none)
	IndexedVector<char> failed_;                         // by node
	IndexedVector<std::vector<int32_t>> former_shards_;  // by node: the shards it left, ascending
	// by node: the shards it stores beyond the layout, ascending
	IndexedVector<std::vector<int32_t>> extra_shards_;
	// By shard: its guests; the nodes that left it and still hold values produced there; the nodes that store its
	// weights beyond the layout. A shard with none has no entry.
	std::map<int32_t, std::set<int32_t>> guests_;
	std::map<int32_t, std::set<int32_t>> former_nodes_;
	std::map<int32_t, std::set<int32_t>> extra_storing_nodes_;
	// By shard, in list order: the nodes on it, and those of them that have not failed.
	IndexedVector<std::vector<int32_t>> nodes_on_;
	IndexedVector<std::vector<int32_t>> alive_nodes_;
	// By stage, ascending: the shard of each guest on one of its shards, and the nodes that store its tables by the
	// layout and have not failed.
	IndexedVector<std::vector<int32_t>> guest_shards_of_stage_;
	IndexedVector<std::vector<int32_t>> present_table_nodes_;
	// The nodes that store a shard's weights by the layout and have not failed, ascending. Shards that the layout
	// gives to the same nodes share one list: by shard, which list is its (no_shard: the layout has none for it).
	IndexedVector<std::vector<int32_t>> present_storing_;
	IndexedVector<int32_t> storing_list_of_shard_;
};

}  // namespace protocol
