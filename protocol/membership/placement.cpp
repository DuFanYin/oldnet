#include "protocol/membership/placement.h"

#include <algorithm>
#include <compare>
#include <span>
#include <utility>

namespace protocol {

// ---- the lists a value's candidates are on

// In the order tried: the shards that produce a value, those that take it, the requester. All nodes that store weights
// or tables are in the first.
enum class CandidateGroup : uint32_t { producers, consumers, requester, none };

// How a node is listed on a shard, in the order tried.
enum class ListedAs : uint32_t { layout_tables, layout_weights, home, guest, former, extra_weights };

// One list of candidates, as one number that sorts in the order tried: by group, then shard, then how its nodes are
// listed.
struct CandidateListId {
	uint32_t order = 0;
	CandidateGroup group() const { return (CandidateGroup)(order >> 28); }
	int32_t shard() const { return (int32_t)(order >> 4 & 0xffffff); }  // for layout_tables: the stage
	ListedAs listed() const { return (ListedAs)(order & 0xf); }
	auto operator<=>(const CandidateListId &) const = default;
};

namespace {

constexpr CandidateListId list_of(CandidateGroup group, int32_t shard = 0, ListedAs listed = {})
{
	return { .order = (uint32_t)group << 28 | (uint32_t)shard << 4 | (uint32_t)listed };
}

constexpr CandidateListId no_list = list_of(CandidateGroup::none);  // sorts after every other

// A candidate's position in the order tried: its list, then its id.
struct CandidateKey {
	CandidateListId list;
	int32_t node = 0;
};

// As one number, in the same order.
uint64_t encode_key(const CandidateKey &key) { return (uint64_t)key.list.order << 32 | (uint32_t)key.node; }
CandidateKey decode_key(uint64_t key)
{
	return { .list = { .order = (uint32_t)(key >> 32) }, .node = (int32_t)(uint32_t)key };
}

const Candidates::ShardRange &shards_in(const Candidates &candidates, CandidateGroup group)
{
	return group == CandidateGroup::producers ? candidates.producer_shards : candidates.consumer_shards;
}

// The first of a value's lists from `start` on (no_list: there is none).
CandidateListId list_from(const Candidates &candidates, CandidateListId start)
{
	if (candidates.tables_of_stage != no_stage) {
		const CandidateListId only =
			list_of(CandidateGroup::producers, candidates.tables_of_stage, ListedAs::layout_tables);
		return only >= start ? only : no_list;
	}
	if (candidates.weights_of_shard != no_shard) {
		for (ListedAs listed :
			{ ListedAs::layout_weights, ListedAs::home, ListedAs::guest, ListedAs::extra_weights }) {
			const CandidateListId list =
				list_of(CandidateGroup::producers, candidates.weights_of_shard, listed);
			if (list >= start)
				return list;
		}
		return no_list;
	}
	for (CandidateGroup group : { CandidateGroup::producers, CandidateGroup::consumers }) {
		const Candidates::ShardRange &shards = shards_in(candidates, group);
		start = std::max(start, list_of(group, shards.first, ListedAs::home));
		// `start` is already past this group.
		if (start.group() != group)
			continue;
		if (start.listed() > (shards.includes_former_nodes ? ListedAs::former : ListedAs::guest))
			start = list_of(group, start.shard() + 1, ListedAs::home);
		if (start.shard() < shards.end)
			return start;
	}
	return no_list;
}

CandidateListId list_after(const Candidates &candidates, CandidateListId list)
{
	// One more in the lowest field: how the nodes are listed.
	return list_from(candidates, { .order = list.order + 1 });
}

// The first id after `node` (no_node: none).
int32_t next_id(std::span<const int32_t> ids, int32_t node)
{
	const auto next = std::upper_bound(ids.begin(), ids.end(), node);
	return next == ids.end() ? no_node : *next;
}

int32_t next_id(const std::map<int32_t, std::set<int32_t>> &nodes_by_shard, int32_t shard, int32_t node)
{
	const auto nodes = nodes_by_shard.find(shard);
	if (nodes == nodes_by_shard.end())
		return no_node;
	const auto next = nodes->second.upper_bound(node);
	return next == nodes->second.end() ? no_node : *next;
}

// The first node after `node` whose home is this shard (no_node: none). They are shard, shard + S, shard + 2 S, ...
int32_t next_home_node(const Layout &layout, int32_t shard, int32_t node)
{
	const int32_t next = node < shard ? shard : node + layout.S - (node - shard) % layout.S;
	return next < layout.N ? next : no_node;
}

void add_member(std::map<int32_t, std::set<int32_t>> &nodes_by_shard, int32_t shard, int32_t node)
{
	nodes_by_shard[shard].insert(node);
}

// Puts a node on an ascending list, or takes it off.
void set_listed(std::vector<int32_t> &ids, int32_t node, bool is_listed)
{
	const auto place = std::lower_bound(ids.begin(), ids.end(), node);
	const bool was_listed = place != ids.end() && *place == node;
	if (is_listed && !was_listed)
		ids.insert(place, node);
	else if (!is_listed && was_listed)
		ids.erase(place);
}

void remove_member(std::map<int32_t, std::set<int32_t>> &nodes_by_shard, int32_t shard, int32_t node)
{
	const auto nodes = nodes_by_shard.find(shard);
	if (nodes == nodes_by_shard.end())
		return;
	nodes->second.erase(node);
	if (nodes->second.empty())
		nodes_by_shard.erase(nodes);
}

// Replaces the shards recorded for a node, in both tables: by node (shards_of_node) and by shard. Repeats, and shards
// the layout does not have, are left out. Returns whether they changed.
bool replace_shards(std::map<int32_t, std::set<int32_t>> &nodes_by_shard, std::vector<int32_t> &shards_of_node,
	int32_t node, const std::vector<int32_t> &shards, const Layout &layout)
{
	std::vector<int32_t> new_shards;
	for (int32_t shard : shards)
		if (layout.is_shard(shard))
			new_shards.push_back(shard);
	std::sort(new_shards.begin(), new_shards.end());
	new_shards.erase(std::unique(new_shards.begin(), new_shards.end()), new_shards.end());
	if (new_shards == shards_of_node)
		return false;
	for (int32_t shard : shards_of_node)
		remove_member(nodes_by_shard, shard, node);
	for (int32_t shard : new_shards)
		add_member(nodes_by_shard, shard, node);
	shards_of_node = std::move(new_shards);
	return true;
}

}  // namespace

Placement::Placement(const Graph &graph)
	: graph(graph),
	  layout(graph.layout),
	  current_shard_((size_t)layout.N),
	  failed_((size_t)layout.N),
	  former_shards_((size_t)layout.N),
	  extra_shards_((size_t)layout.N),
	  nodes_on_((size_t)layout.S),
	  guest_shards_of_stage_((size_t)layout.G),
	  present_table_nodes_((size_t)layout.G),
	  storing_list_of_shard_((size_t)layout.S, no_shard)
{
	for (int32_t node = 0; node < layout.N; node++) {
		current_shard_[(size_t)node] = layout.home_shard(node);
		nodes_on_[(size_t)layout.home_shard(node)].push_back(node);
	}
	alive_nodes_ = nodes_on_;
	for (int stage : layout.table_stages)
		for (int32_t node = 0; node < layout.N; node++)
			if (layout.assigns_tables(node, stage))
				present_table_nodes_[(size_t)stage].push_back(node);
	const std::vector<std::vector<int>> &assigned = layout.assigned_nodes_by_shard;
	for (size_t shard = 0; shard < std::min(assigned.size(), (size_t)layout.S); shard++) {
		const bool shares_list = shard > 0 && assigned[shard] == assigned[shard - 1];
		if (!shares_list) {
			present_storing_.emplace_back(assigned[shard].begin(), assigned[shard].end());
			std::sort(present_storing_.back().begin(), present_storing_.back().end());
		}
		storing_list_of_shard_[shard] = (int32_t)present_storing_.size() - 1;
	}
}

const std::vector<int32_t> &Placement::present_storing(int32_t shard) const
{
	static const std::vector<int32_t> none;
	const int32_t list = layout.is_shard(shard) ? storing_list_of_shard_[(size_t)shard] : no_shard;
	return list == no_shard ? none : present_storing_[(size_t)list];
}

// ---- the order a value's candidates are tried in

std::optional<uint64_t> Placement::candidate_key(const Candidates &candidates, int32_t node) const
{
	const CandidateListId list = first_list(candidates, node);
	if (list == no_list)
		return std::nullopt;
	return encode_key({ .list = list, .node = node });
}

// The first of a value's lists that has the node (no_list: it is no candidate).
CandidateListId Placement::first_list(const Candidates &candidates, int32_t node) const
{
	if (candidates.requester != no_node && node == candidates.requester)
		return list_of(CandidateGroup::requester);
	if (!layout.is_node(node))
		return no_list;
	if (candidates.tables_of_stage != no_stage) {
		if (!layout.assigns_tables(node, candidates.tables_of_stage))
			return no_list;
		return list_of(CandidateGroup::producers, candidates.tables_of_stage, ListedAs::layout_tables);
	}
	const int32_t home = layout.home_shard(node);
	const int32_t guest_shard = guest_shard_of(node);
	if (candidates.weights_of_shard != no_shard) {
		const int32_t shard = candidates.weights_of_shard;
		const std::vector<int32_t> &extra_shards = extra_shards_[(size_t)node];
		if ((size_t)node < layout.assigned_shards_by_node.size() &&
			layout.assigned_shards_by_node[(size_t)node].count(shard))
			return list_of(CandidateGroup::producers, shard, ListedAs::layout_weights);
		if (home == shard)
			return list_of(CandidateGroup::producers, shard, ListedAs::home);
		if (guest_shard == shard)
			return list_of(CandidateGroup::producers, shard, ListedAs::guest);
		if (std::binary_search(extra_shards.begin(), extra_shards.end(), shard))
			return list_of(CandidateGroup::producers, shard, ListedAs::extra_weights);
		return no_list;
	}
	CandidateListId first = no_list;
	for (CandidateGroup group : { CandidateGroup::producers, CandidateGroup::consumers }) {
		const Candidates::ShardRange &shards = shards_in(candidates, group);
		if (shards.contains(home))
			first = std::min(first, list_of(group, home, ListedAs::home));
		if (shards.contains(guest_shard))
			first = std::min(first, list_of(group, guest_shard, ListedAs::guest));
		if (!shards.includes_former_nodes)
			continue;
		for (int32_t shard : former_shards_[(size_t)node])
			if (shards.contains(shard))
				first = std::min(first, list_of(group, shard, ListedAs::former));
	}
	return first;
}

std::vector<int32_t> Placement::candidate_nodes(const Candidates &candidates) const
{
	std::vector<int32_t> nodes;
	for (std::optional<uint64_t> key = next_key_from(candidates, 0); key; key = next_key_from(candidates, *key + 1))
		nodes.push_back(node_of_key(*key));
	return nodes;
}

// The first node after `node` on a list (no_node: none).
int32_t Placement::node_after(const CandidateListId &list, int32_t node) const
{
	switch (list.listed()) {
	case ListedAs::layout_tables:
		return next_id(present_table_nodes_[(size_t)list.shard()], node);
	case ListedAs::layout_weights:
		return next_id(present_storing(list.shard()), node);
	case ListedAs::home:
		return next_home_node(layout, list.shard(), node);
	case ListedAs::guest:
		return next_id(guests_, list.shard(), node);
	case ListedAs::former:
		return next_id(former_nodes_, list.shard(), node);
	case ListedAs::extra_weights:
		return next_id(extra_storing_nodes_, list.shard(), node);
	}
	return no_node;
}

// Walks the lists in the order tried. A node is returned only from the first list it is on, so it comes once. Of a
// stored value's lists, those by the layout hold no failed node; the few failed nodes on its other lists are passed.
std::optional<uint64_t> Placement::next_key_from(const Candidates &candidates, uint64_t start) const
{
	constexpr int32_t before_first = -1;
	const bool is_stored = candidates.tables_of_stage != no_stage || candidates.weights_of_shard != no_shard;
	const CandidateKey key = decode_key(start);
	CandidateListId list = list_from(candidates, key.list);
	int32_t node = list == key.list ? key.node - 1 : before_first;
	while (list != no_list) {
		node = node_after(list, node);
		if (node == no_node) {
			list = list_after(candidates, list);
			node = before_first;
		} else if (!(is_stored && failed_[(size_t)node]) && first_list(candidates, node) == list)
			return encode_key({ .list = list, .node = node });
	}
	const uint64_t requester =
		encode_key({ .list = list_of(CandidateGroup::requester), .node = candidates.requester });
	if (candidates.requester == no_node || start > requester)
		return std::nullopt;
	return requester;
}

std::optional<int32_t> Placement::advance_cursor(
	const Candidates &candidates, CandidateCursor &cursor, uint64_t start_key) const
{
	if (!cursor.is_started)
		cursor = { .is_started = true, .start = start_key, .next_key = start_key };
	std::optional<uint64_t> key = next_key_from(candidates, cursor.next_key);
	if (!key && !cursor.has_wrapped) {
		cursor.has_wrapped = true;
		key = next_key_from(candidates, 0);
	}
	if (!key || (cursor.has_wrapped && *key >= cursor.start))
		return std::nullopt;
	cursor.next_key = *key + 1;
	return node_of_key(*key);
}

// Shard s is the home of the nodes s, s + S, ...: N / S of them, and one more if s < N % S. So of `shards` the first
// `larger_shards` have one more than the others.
int32_t Placement::home_node_at(
	const Candidates::ShardRange &shards, const AskerPlace &asker, uint32_t places_after) const
{
	const uint32_t per_shard = (uint32_t)(layout.N / layout.S);
	const uint32_t shard_count = (uint32_t)(shards.end - shards.first);
	const uint32_t larger_shards =
		(uint32_t)std::clamp(layout.N % layout.S - shards.first, 0, shards.end - shards.first);
	const uint32_t total = shard_count * per_shard + larger_shards;
	// None of these shards is a node's home (fewer nodes than shards): any start will do.
	if (total == 0)
		return shards.first;
	const uint32_t shard = asker.shard_in_stage % shard_count;
	const uint32_t home_count = per_shard + (shard < larger_shards);
	const uint32_t homes_before = shard * per_shard + std::min(shard, larger_shards);
	// On a shard that is nobody's home the asker starts at the first home node after it.
	const uint32_t in_shard = home_count > 0 ? asker.position_in_shard % home_count : 0;
	uint32_t index = (homes_before + in_shard + places_after) % total;
	const uint32_t in_larger_shards = larger_shards * (per_shard + 1);
	if (index < in_larger_shards)
		return shards.first + (int32_t)(index / (per_shard + 1)) +
			(int32_t)(index % (per_shard + 1)) * layout.S;
	index -= in_larger_shards;
	return shards.first + (int32_t)(larger_shards + index / per_shard) + (int32_t)(index % per_shard) * layout.S;
}

uint64_t Placement::start_key_for(const Candidates &candidates, const AskerPlace &asker, uint32_t places_after) const
{
	if (candidates.tables_of_stage != no_stage || candidates.weights_of_shard != no_shard) {
		const std::vector<int32_t> &nodes = candidates.tables_of_stage != no_stage
			? present_table_nodes_[(size_t)candidates.tables_of_stage]
			: present_storing(candidates.weights_of_shard);
		if (nodes.empty())
			return 0;
		const CandidateListId first = list_from(candidates, list_of(CandidateGroup::producers));
		return encode_key(
			{ .list = first, .node = nodes[(asker.position_in_stage + places_after) % nodes.size()] });
	}
	const bool has_producers = candidates.producer_shards.first < candidates.producer_shards.end;
	const CandidateGroup group = has_producers ? CandidateGroup::producers : CandidateGroup::consumers;
	const Candidates::ShardRange &shards = shards_in(candidates, group);
	if (shards.first >= shards.end)
		return 0;
	const int32_t node = home_node_at(shards, asker, places_after);
	return encode_key({ .list = list_of(group, layout.home_shard(node), ListedAs::home), .node = node });
}

// ---- a shard's nodes

int32_t Placement::guest_shard_of(int32_t node) const
{
	if (!layout.is_node(node) || current_shard_[(size_t)node] == layout.home_shard(node))
		return no_shard;
	return current_shard_[(size_t)node];
}

std::vector<int32_t> Placement::listed_nodes(int32_t shard) const
{
	std::vector<int32_t> nodes;
	if (!layout.is_shard(shard))
		return nodes;
	for (int32_t node = shard; node < layout.N; node += layout.S)
		nodes.push_back(node);
	if (const auto guests = guests_.find(shard); guests != guests_.end())
		nodes.insert(nodes.end(), guests->second.begin(), guests->second.end());
	return nodes;
}

uint32_t Placement::count_listed_before(int stage, int32_t shard) const
{
	const int32_t first_shard = stage * layout.P;
	const int32_t shards_before = shard - first_shard;
	// Each shard is the home of N / S nodes, and the first N % S of all shards of one more.
	const int32_t homes =
		shards_before * (layout.N / layout.S) + std::clamp(layout.N % layout.S - first_shard, 0, shards_before);
	const std::vector<int32_t> &guest_shards = guest_shards_of_stage_[(size_t)stage];
	const auto guests = std::lower_bound(guest_shards.begin(), guest_shards.end(), shard) - guest_shards.begin();
	return (uint32_t)(homes + guests);
}

uint32_t Placement::position_in_listed_nodes(int32_t shard, int32_t node) const
{
	if (layout.home_shard(node) == shard)
		return (uint32_t)(node / layout.S);
	const std::vector<int32_t> &list = nodes_on_[(size_t)shard];
	const auto is_home = [&](int32_t listed) { return layout.home_shard(listed) == shard; };
	const size_t first_guest = (size_t)(std::partition_point(list.begin(), list.end(), is_home) - list.begin());
	const int32_t homes = (layout.N - shard + layout.S - 1) / layout.S;  // wherever they are now
	return (uint32_t)homes + (uint32_t)(index_among_present(list, shard, node) - first_guest);
}

// Where a list of a shard's nodes has the node, or would have it: first the nodes whose home it is, then its guests,
// each by id.
size_t Placement::index_among_present(const std::vector<int32_t> &list, int32_t shard, int32_t node) const
{
	const auto order = [&](int32_t listed) { return std::pair(layout.home_shard(listed) != shard, listed); };
	return (size_t)(std::ranges::lower_bound(list, order(node), {}, order) - list.begin());
}

int32_t Placement::counterpart(const ValueName &name, int32_t shard, int32_t asker, Present present) const
{
	const int32_t producer_shard = graph.producer_shard_for(name, shard);
	if (producer_shard == no_shard || producer_shard == shard)
		return no_node;
	const std::vector<std::vector<int32_t>> &nodes = present == Present::alive ? alive_nodes_ : nodes_on_;
	const std::vector<int32_t> &askers = nodes[(size_t)shard];
	const std::vector<int32_t> &producers = nodes[(size_t)producer_shard];
	// By its own placement the asker is at its home, which may be the producing shard. It is skipped.
	const size_t asker_index = index_among_present(producers, producer_shard, asker);
	const bool lists_asker = asker_index < producers.size() && producers[asker_index] == asker;
	const size_t other_count = producers.size() - lists_asker;
	if (other_count == 0)
		return no_node;
	size_t index = index_among_present(askers, shard, asker) % other_count;
	if (lists_asker && index >= asker_index)
		index++;
	return producers[index];
}

bool Placement::is_paired_first(const ValueName &name, int32_t shard, int32_t asker) const
{
	const int32_t producer_shard = graph.producer_shard_for(name, shard);
	if (producer_shard == no_shard || producer_shard == shard)
		return false;
	const std::vector<int32_t> &producers = alive_nodes_[(size_t)producer_shard];
	const size_t asker_index = index_among_present(producers, producer_shard, asker);
	const bool lists_asker = asker_index < producers.size() && producers[asker_index] == asker;
	return index_among_present(alive_nodes_[(size_t)shard], shard, asker) < producers.size() - lists_asker;
}

// ---- what a node says

bool Placement::update_node(int32_t node, int32_t shard, const std::vector<int32_t> &former_shards,
	const std::vector<int32_t> &extra_shards)
{
	if (!layout.is_node(node))
		return false;
	const bool has_moved = move_to(node, shard);
	const bool former_changed =
		replace_shards(former_nodes_, former_shards_[(size_t)node], node, former_shards, layout);
	const bool extra_changed =
		replace_shards(extra_storing_nodes_, extra_shards_[(size_t)node], node, extra_shards, layout);
	return has_moved || former_changed || extra_changed;
}

// Returns whether the node was elsewhere before.
bool Placement::move_to(int32_t node, int32_t shard)
{
	const int32_t before = current_shard_[(size_t)node];
	if (shard == before)
		return false;
	if (before != no_shard)
		leave_shard(node, before);
	if (shard != no_shard)
		enter_shard(node, shard);
	current_shard_[(size_t)node] = shard;
	return true;
}

void Placement::enter_shard(int32_t node, int32_t shard)
{
	add_listed(nodes_on_[(size_t)shard], shard, node);
	if (!failed_[(size_t)node])
		add_listed(alive_nodes_[(size_t)shard], shard, node);
	if (shard == layout.home_shard(node))
		return;
	add_member(guests_, shard, node);
	std::vector<int32_t> &guest_shards = guest_shards_of_stage_[(size_t)layout.stage(shard)];
	guest_shards.insert(std::lower_bound(guest_shards.begin(), guest_shards.end(), shard), shard);
}

void Placement::leave_shard(int32_t node, int32_t shard)
{
	remove_listed(nodes_on_[(size_t)shard], shard, node);
	if (!failed_[(size_t)node])
		remove_listed(alive_nodes_[(size_t)shard], shard, node);
	// Its home's list keeps it (listed_nodes).
	if (shard == layout.home_shard(node))
		return;
	remove_member(guests_, shard, node);
	std::vector<int32_t> &guest_shards = guest_shards_of_stage_[(size_t)layout.stage(shard)];
	guest_shards.erase(std::lower_bound(guest_shards.begin(), guest_shards.end(), shard));
}

void Placement::add_listed(std::vector<int32_t> &list, int32_t shard, int32_t node)
{
	const size_t index = index_among_present(list, shard, node);
	if (index == list.size() || list[index] != node)
		list.insert(list.begin() + (ptrdiff_t)index, node);
}

void Placement::remove_listed(std::vector<int32_t> &list, int32_t shard, int32_t node)
{
	const size_t index = index_among_present(list, shard, node);
	if (index < list.size() && list[index] == node)
		list.erase(list.begin() + (ptrdiff_t)index);
}

void Placement::set_failed(int32_t node, bool has_failed)
{
	if (!layout.is_node(node) || (bool)failed_[(size_t)node] == has_failed)
		return;
	failed_[(size_t)node] = has_failed;
	int32_t last_list = no_shard;
	for (int assigned_shard : layout.assigned_shards(node)) {
		const int32_t list = storing_list_of_shard_[(size_t)assigned_shard];
		if (list != no_shard && list != last_list)
			set_listed(present_storing_[(size_t)list], node, !has_failed);
		last_list = list;
	}
	for (int stage : layout.table_stages)
		if (layout.assigns_tables(node, stage))
			set_listed(present_table_nodes_[(size_t)stage], node, !has_failed);
	const int32_t shard = current_shard_[(size_t)node];
	if (shard == no_shard)
		return;
	if (has_failed)
		remove_listed(alive_nodes_[(size_t)shard], shard, node);
	else
		add_listed(alive_nodes_[(size_t)shard], shard, node);
}

}  // namespace protocol
