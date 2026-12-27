#include "protocol/exchange/fetch_table.h"

#include <format>

namespace protocol {

// ---- one fetch

FetchState::LostPieces FetchState::take_lost_pieces(uint64_t now)
{
	if (loss_deadline_ == 0 || now < loss_deadline_)
		return {};
	const LostPieces lost{ .sender = lost_sender_, .covers_all_missing = loss_covers_all_missing_ };
	loss_deadline_ = 0;
	loss_covers_all_missing_ = false;
	lost_sender_ = no_node;
	return lost;
}

void FetchState::start_attempt(int32_t counterpart, bool is_counterpart_silent, uint64_t now)
{
	if (missing_since_ == 0)
		missing_since_ = now;
	if (is_stalled_)
		skip_node(last_answer_.node);
	is_stalled_ = false;
	// A new counterpart has not failed to answer.
	is_counterpart_unresponsive_ =
		(is_counterpart_unresponsive_ || is_counterpart_silent) && counterpart == counterpart_;
	counterpart_ = counterpart;
}

void FetchState::start_new_round()
{
	skipped_nodes_.clear();
	cursor_ = {};
	is_counterpart_unresponsive_ = false;
}

void FetchState::skip_node(int32_t node)
{
	if (is_skipped(node))
		return;
	if (skipped_nodes_.size() == max_remembered_nodes)
		skipped_nodes_.erase(skipped_nodes_.begin());
	skipped_nodes_.push_back(node);
}

void FetchState::unskip_node(int32_t node)
{
	const auto found = std::find(skipped_nodes_.begin(), skipped_nodes_.end(), node);
	if (found != skipped_nodes_.end())
		skipped_nodes_.erase(found);
}

void FetchState::record_sender(int32_t node)
{
	unskip_node(node);
	if (last_answer_.node == node) {
		last_answer_.has_sent = true;
		is_stalled_ = false;
	}
}

void FetchState::record_holder(int32_t node, const Incarnation &incarnation)
{
	if (node == asked_node_ || known_holder_ != asked_node_) {
		known_holder_ = node;
		known_holder_incarnation_ = incarnation;
	}
}

void FetchState::update_stalled(const Answer &answer, const Stamp &stamp, uint64_t min_gap)
{
	if (answer.is_reading) {
		last_answer_ = {};
		is_stalled_ = false;
		return;
	}
	const bool is_comparable = last_answer_.node == known_holder_ &&
		last_answer_.stamp.incarnation == stamp.incarnation && last_answer_.priority == priority_;
	if (is_comparable && stamp.time < last_answer_.stamp.time + min_gap)
		return;
	is_stalled_ = is_comparable && !last_answer_.has_sent && answer.bytes_ahead >= last_answer_.bytes_ahead;
	last_answer_ = LastAnswer{ .node = known_holder_,
		.stamp = stamp,
		.priority = priority_,
		.bytes_ahead = answer.bytes_ahead,
		.has_sent = false };
}

void FetchState::add_switched_from(int32_t node)
{
	const auto found = std::lower_bound(switched_from_.begin(), switched_from_.end(), node);
	if (found != switched_from_.end() && *found == node)
		return;
	switched_from_.insert(found, node);
	if (switched_from_.size() <= max_remembered_nodes)
		return;
	const bool is_least = switched_from_.front() == node;
	switched_from_.erase(switched_from_.begin() + (is_least ? 1 : 0));
}

void FetchState::drop_switched_from(int32_t node)
{
	const auto found = std::lower_bound(switched_from_.begin(), switched_from_.end(), node);
	if (found != switched_from_.end() && *found == node)
		switched_from_.erase(found);
}

// ----

FetchTable::DuplicateCounts &FetchTable::DuplicateCounts::operator+=(const DuplicateCounts &other)
{
	switches += other.switches;
	left_in_flight += other.left_in_flight;
	after_switch += other.after_switch;
	from_search += other.from_search;
	return *this;
}

FetchTable::~FetchTable()
{
	for (const auto &[name, fetch] : states_)
		count_asked(fetch, -1);
}

// ---- the missing values

void FetchTable::resize_groups(size_t count)
{
	for (size_t group = count; group < groups_.size(); group++)
		resize_group(group, 0);
	groups_.resize(count);
}

void FetchTable::resize_group(size_t group, size_t count)
{
	for (size_t index = count; index < groups_[group].size(); index++)
		set_missing(group, index, std::nullopt);
	groups_[group].resize(count);
}

void FetchTable::set_missing(size_t group, const std::vector<MissingValue> &missing_values)
{
	resize_group(group, missing_values.size());
	for (size_t index = 0; index < missing_values.size(); index++)
		set_missing(group, index, missing_values[index]);
}

void FetchTable::set_missing(size_t group, size_t index, const std::optional<MissingValue> &missing_value)
{
	std::optional<MissingValue> &current = groups_[group][index];
	if (current == missing_value)
		return;
	const FetchState::ListPosition position{ .group = (uint32_t)group, .index = (uint32_t)index };
	const bool is_same_name = current && missing_value && current->name == missing_value->name;
	if (current && !is_same_name)
		remove_position(current->name, position);
	current = missing_value;
	if (!missing_value)
		return;
	if (!is_same_name)
		add_position(missing_value->name, position);
	FetchState *fetch = find(missing_value->name);
	if (!fetch)
		return;
	// At a higher priority than it was asked with, the value is asked for again now, so that the node asked sends
	// it at that priority. A suspended fetch is due because its entry changed.
	const bool is_higher_priority = fetch->position() == position && missing_value->priority < fetch->priority_;
	const bool is_suspended = fetch->suspended_until_ != 0;
	if (is_higher_priority || is_suspended)
		make_due(*fetch);
}

void FetchTable::add_position(const ValueName &name, const FetchState::ListPosition &position)
{
	const auto [entry, is_new] = states_.try_emplace(name);
	FetchState &fetch = entry->second;
	if (is_new)
		fetch.order_entry_ = by_asked_at_.insert(by_asked_at_.begin(), &fetch);
	const auto next = std::lower_bound(fetch.positions_.begin(), fetch.positions_.end(), position);
	if (next == fetch.positions_.end() || *next != position)
		fetch.positions_.insert(next, position);
}

void FetchTable::remove_position(const ValueName &name, const FetchState::ListPosition &position)
{
	FetchState *fetch = find(name);
	// A value that arrived whole has no fetch.
	if (!fetch)
		return;
	std::erase(fetch->positions_, position);
	// If another place still lists the value, it may want it differently, so a suspension ends.
	if (fetch->positions_.empty())
		unwanted_names_.push_back(name);
	else if (fetch->suspended_until_ != 0)
		make_due(*fetch);
}

bool FetchTable::is_missing_at(const ValueName &name, const FetchState::ListPosition &position) const
{
	if (position.group >= groups_.size() || position.index >= groups_[position.group].size())
		return false;
	const std::optional<MissingValue> &missing_value = groups_[position.group][position.index];
	return missing_value && missing_value->name == name;
}

bool FetchTable::is_first_position(const ValueName &name, const FetchState::ListPosition &position) const
{
	const FetchState *fetch = find(name);
	return fetch && fetch->position() == position;
}

void FetchTable::commit()
{
	for (const auto &[name, positions] : std::exchange(completed_, {}))
		for (const FetchState::ListPosition &position : positions)
			if (is_missing_at(name, position))
				add_position(name, position);
	for (const ValueName &name : std::exchange(unwanted_names_, {})) {
		const auto entry = states_.find(name);
		// The fetch ended already, or another place lists the value since.
		if (entry == states_.end() || !entry->second.positions_.empty())
			continue;
		erase(entry);
		if (assemblies_.erase(name) > 0 && arriving_changed_)
			arriving_changed_->push_back(name);
	}
}

void FetchTable::replace_all(const std::vector<MissingValue> &missing_values)
{
	resize_groups(1);
	set_missing(0, missing_values);
	commit();
}

std::vector<MissingValue> FetchTable::missing_values() const
{
	std::vector<MissingValue> out;
	for (uint32_t group = 0; group < groups_.size(); group++)
		for (uint32_t index = 0; index < groups_[group].size(); index++) {
			const std::optional<MissingValue> &missing_value = groups_[group][index];
			if (missing_value && is_first_position(missing_value->name, { group, index }))
				out.push_back(*missing_value);
		}
	return out;
}

const FetchState *FetchTable::find(const ValueName &name) const
{
	const auto found = states_.find(name);
	return found != states_.end() ? &found->second : nullptr;
}

const PieceAssembly *FetchTable::find_assembly(const ValueName &name) const
{
	const auto found = assemblies_.find(name);
	return found != assemblies_.end() ? &found->second : nullptr;
}

bool FetchTable::are_partial_sums_expected(const FetchState &sum) const
{
	for (const std::optional<MissingValue> &missing_value : groups_[sum.position().group]) {
		if (!missing_value || missing_value->name.kind != ValueKind::partial_sum)
			continue;
		const FetchState *partial_sum = find(missing_value->name);
		if (partial_sum && !partial_sum->is_expected_soon())
			return false;
	}
	return true;
}

bool FetchTable::is_fetching(Priority priority) const
{
	return std::any_of(states_.begin(), states_.end(), [&](const auto &entry) {
		const FetchState &fetch = entry.second;
		if (fetch.waits_for_slot_)
			return missing_value(fetch).priority == priority;
		return fetch.asked_node_ != no_node && fetch.priority_ == priority;
	});
}

void FetchTable::erase(std::map<ValueName, FetchState>::iterator entry)
{
	count_asked(entry->second, -1);
	ended_.push_back(entry->first);
	end_suspension(entry->second).erase(entry->second.order_entry_);
	states_.erase(entry);
}

void FetchTable::count_asked(const FetchState &fetch, int delta)
{
	if (slots_ && fetch.asked_node_ != no_node && fetch.priority_ != Priority::step)
		slots_->add_asked_count(fetch.asked_node_, delta);
}

// ---- asking

std::vector<FetchState *> FetchTable::collect_due(
	const std::vector<int32_t> &changed_nodes, uint64_t now, uint64_t retry_interval)
{
	for (int32_t node : changed_nodes) {
		auto suspended = suspended_by_asked_node_.find(node);
		while (suspended != suspended_by_asked_node_.end()) {
			make_due(*suspended->second);
			suspended = suspended_by_asked_node_.find(node);
		}
	}
	while (!suspended_by_time_.empty() && suspended_by_time_.begin()->first <= now)
		make_due(*suspended_by_time_.begin()->second);
	make_lost_due(now);

	std::vector<FetchState *> due;
	for (FetchState *fetch : by_asked_at_) {
		if (!fetch->is_due_now() && now - fetch->asked_at_ < retry_interval)
			break;
		due.push_back(fetch);
	}
	std::sort(due.begin(), due.end(),
		[](const FetchState *a, const FetchState *b) { return a->position() < b->position(); });
	return due;
}

bool FetchTable::verify_due(const std::vector<FetchState *> &due, uint64_t now, uint64_t retry_interval) const
{
	std::vector<const FetchState *> expected;
	std::set<ValueName> names;
	size_t suspended_count = 0;
	for (uint32_t group = 0; group < groups_.size(); group++)
		for (uint32_t index = 0; index < groups_[group].size(); index++) {
			const std::optional<MissingValue> &missing_value = groups_[group][index];
			if (!missing_value || !names.insert(missing_value->name).second)
				continue;
			const FetchState *fetch = find(missing_value->name);
			if (!fetch || fetch->position() != FetchState::ListPosition{ group, index })
				return false;
			const bool is_suspended = fetch->suspended_until_ != 0;
			// collect_due should have ended this suspension.
			if (is_suspended && fetch->suspended_until_ <= now)
				return false;
			if (is_suspended)
				suspended_count++;
			else if (fetch->is_due_now() || now - fetch->asked_at_ >= retry_interval)
				expected.push_back(fetch);
		}
	return names.size() == states_.size() && std::equal(expected.begin(), expected.end(), due.begin(), due.end()) &&
		suspended_count == suspended_.size();
}

void FetchTable::make_due(FetchState &fetch)
{
	std::list<FetchState *> &list = end_suspension(fetch);
	fetch.asked_at_ = 0;
	by_asked_at_.splice(by_asked_at_.begin(), list, fetch.order_entry_);
}

void FetchTable::restart_retry_interval(FetchState &fetch, uint64_t now)
{
	std::list<FetchState *> &list = end_suspension(fetch);
	fetch.asked_at_ = now;
	by_asked_at_.splice(by_asked_at_.end(), list, fetch.order_entry_);
}

void FetchTable::set_asked_node(FetchState &fetch, int32_t node, TargetRole role, uint64_t now)
{
	restart_retry_interval(fetch, now);
	if (node != fetch.asked_node_)
		fetch.last_answer_ = {};
	if (node == no_node)
		return;
	count_asked(fetch, -1);
	if (node != fetch.asked_node_)
		record_switch(fetch, node);
	fetch.asked_node_ = node;
	fetch.role_ = role;
	fetch.priority_ = missing_value(fetch).priority;
	count_asked(fetch, 1);
	fetch.last_asked_at_ = now;
}

std::vector<Ask> FetchTable::make_asks(FetchState &fetch, uint32_t window, const FetchState::LostPieces &lost)
{
	const MissingValue &missing = missing_value(fetch);
	const PieceAssembly *assembly = find_assembly(missing.name);
	PieceAssembly::MissingPieces missing_pieces;
	if (assembly)
		missing_pieces = assembly->find_missing(window);
	if (missing_pieces.gaps.empty())
		missing_pieces.gaps.push_back({ .offset = missing_pieces.first_offset, .length = window });
	fetch.window_offset_ = missing_pieces.first_offset;
	fetch.window_length_ = window;
	fetch.may_still_send_ = true;

	const bool is_lost_here = lost.sender != no_node && lost.sender == fetch.asked_node_;
	const bool is_only_parity_group_lost =
		is_lost_here && !lost.covers_all_missing && assembly && assembly->kept_parity;
	if (is_only_parity_group_lost)
		missing_pieces.gaps = assembly->find_missing_in_parity_group();
	const bool is_for_lost_bytes = is_lost_here && (lost.covers_all_missing || is_only_parity_group_lost);

	std::vector<Ask> asks;
	for (const PieceAssembly::Gap &gap : missing_pieces.gaps)
		asks.push_back(Ask{ .name = missing.name,
			.offset = gap.offset,
			.length = gap.length,
			.only_if_held = needs_slot(missing),
			.priority = missing.priority,
			.is_for_lost_bytes = is_for_lost_bytes });
	return asks;
}

void FetchTable::suspend_until(FetchState &fetch, uint64_t until)
{
	if (fetch.suspended_until_ != 0 && fetch.suspended_until_ <= until)
		return;
	std::list<FetchState *> &list = end_suspension(fetch);
	fetch.suspended_until_ = until;
	fetch.by_time_entry_ = suspended_by_time_.emplace(until, &fetch);
	fetch.by_asked_node_entry_ = suspended_by_asked_node_.emplace(fetch.asked_node_, &fetch);
	suspended_.splice(suspended_.end(), list, fetch.order_entry_);
}

void FetchTable::limit_suspension(FetchState &fetch, uint64_t deadline)
{
	if (fetch.suspended_until_ > deadline)
		suspend_until(fetch, deadline);
}

std::list<FetchState *> &FetchTable::end_suspension(FetchState &fetch)
{
	if (fetch.suspended_until_ == 0)
		return by_asked_at_;
	suspended_by_time_.erase(fetch.by_time_entry_);
	suspended_by_asked_node_.erase(fetch.by_asked_node_entry_);
	fetch.suspended_until_ = 0;
	return suspended_;
}

// ---- what comes

void FetchTable::record_answer(
	const Answer &answer, int32_t node, const Stamp &stamp, const std::array<uint64_t, priority_count> &min_gaps)
{
	FetchState *fetch = find(answer.name);
	if (!fetch)
		return;
	if (answer.is_held)
		record_held(*fetch, answer, node, stamp, min_gaps[(size_t)fetch->priority_]);
	else
		record_not_held(*fetch, node, answer.is_ask_kept);
}

void FetchTable::record_not_held(FetchState &fetch, int32_t node, bool is_ask_kept)
{
	if (fetch.known_holder_ == node)
		fetch.known_holder_ = no_node;
	if (fetch.asked_node_ != node)
		return;
	// A node that keeps the ask sends the value once it has it.
	fetch.may_still_send_ = is_ask_kept;
	if (fetch.is_from_holder()) {
		fetch.skip_node(node);
		make_due(fetch);
	} else if (!is_ask_kept && fetch.suspended_until_ != 0) {
		make_due(fetch);
	}
}

void FetchTable::record_held(
	FetchState &fetch, const Answer &answer, int32_t node, const Stamp &stamp, uint64_t min_gap)
{
	fetch.record_holder(node, stamp.incarnation);
	// The node is to be asked as a holder now.
	if (fetch.suspended_until_ != 0)
		make_due(fetch);
	if (fetch.known_holder_ == node)
		fetch.update_stalled(answer, stamp, min_gap);
}

PieceAssembly &FetchTable::start_assembly(const ValueName &name)
{
	const auto [assembly, is_new] = assemblies_.try_emplace(name);
	if (is_new && arriving_changed_)
		arriving_changed_->push_back(name);
	return assembly->second;
}

// A piece counts whichever node sent it: a value's bytes are the same on every node.
FetchTable::PieceResult FetchTable::take_piece(
	const Piece &piece, int32_t node, const Incarnation &incarnation, uint64_t now, uint64_t jitter_span)
{
	const auto entry = states_.find(piece.name);
	if (entry == states_.end() || !PieceAssembly::is_valid(piece))
		return {};
	FetchState &fetch = entry->second;
	PieceResult result{ .is_accepted = true,
		.is_first = !assemblies_.contains(piece.name),
		.is_stored = false,
		.priority = fetch.priority_,
		.whole = {} };
	PieceAssembly &assembly = start_assembly(piece.name);
	const PieceAssembly::AddResult put_result = assembly.add_piece(piece);
	count_unsized_switches(fetch, assembly.total_bytes);
	if (put_result == PieceAssembly::AddResult::nothing) {
		// A duplicate still shows that the node is sending.
		count_duplicate(fetch, piece, node);
		fetch.record_holder(node, incarnation);
		fetch.record_sender(node);
		result.is_accepted = false;
		return result;
	}
	if (put_result == PieceAssembly::AddResult::parity_kept) {
		// The pieces of its group were sent before it: those still missing one jitter span from now are lost.
		fetch.record_sender(node);
		set_loss_deadline(fetch, now + jitter_span, false, node);
		return result;
	}
	fetch.record_holder(node, incarnation);
	fetch.record_sender(node);
	result.is_stored = true;
	if (assembly.missing_count == 0)
		result.whole = finish_value(entry);
	else
		on_piece_stored(fetch, assembly, now);
	return result;
}

void FetchTable::on_piece_stored(FetchState &fetch, const PieceAssembly &assembly, uint64_t now)
{
	// The node asked had kept the ask, and the value is arriving now. The rest is asked for one retry interval
	// after this piece.
	if (fetch.suspended_until_ != 0)
		restart_retry_interval(fetch, now);
	// No kept parity is left: nothing of its group is missing.
	if (!fetch.loss_covers_all_missing_ && !assembly.kept_parity)
		fetch.loss_deadline_ = 0;
	// A piece does not postpone the retry, because a node sends only while it is asked. Half of the window has
	// arrived: more is asked for at once.
	if (assembly.has_first_half_of_window(fetch.window_offset_, fetch.window_length_))
		make_due(fetch);
}

std::vector<char> FetchTable::finish_value(std::map<ValueName, FetchState>::iterator entry)
{
	const ValueName name = entry->first;
	const auto assembly = assemblies_.find(name);
	std::vector<char> bytes = std::move(assembly->second.bytes);
	assemblies_.erase(assembly);
	if (arriving_changed_)
		arriving_changed_->push_back(name);
	completed_.emplace_back(name, std::move(entry->second.positions_));
	erase(entry);
	return bytes;
}

// ---- what switching from one node to another cost

// How many pieces of a value of `total` bytes lie in this window.
static uint32_t count_pieces_in_window(uint32_t offset, uint32_t length, uint32_t total_bytes)
{
	return count_pieces(std::min(length, total_bytes - std::min(offset, total_bytes)));
}

void FetchTable::record_switch(FetchState &fetch, int32_t node)
{
	const bool may_still_send = fetch.asked_node_ != no_node && fetch.may_still_send_;
	if (may_still_send) {
		fetch.add_switched_from(fetch.asked_node_);
		duplicate_counts_.switches++;
		const PieceAssembly *assembly = find_assembly(missing_value(fetch).name);
		if (assembly && !assembly->arrived.empty()) {
			duplicate_counts_.left_in_flight += count_pieces_in_window(
				fetch.window_offset_, fetch.window_length_, assembly->total_bytes);
		} else {
			fetch.unsized_switches_++;
			fetch.unsized_window_ = std::max(fetch.unsized_window_, fetch.window_length_);
		}
	}
	fetch.drop_switched_from(node);
	fetch.may_still_send_ = false;
}

void FetchTable::count_unsized_switches(FetchState &fetch, uint32_t total_bytes)
{
	if (fetch.unsized_switches_ == 0)
		return;
	duplicate_counts_.left_in_flight +=
		(uint64_t)fetch.unsized_switches_ * count_pieces_in_window(0, fetch.unsized_window_, total_bytes);
	fetch.unsized_switches_ = 0;
}

void FetchTable::count_duplicate(const FetchState &fetch, const Piece &piece, int32_t node)
{
	if (piece.parity_count != 0 || node == fetch.asked_node_)
		return;
	if (std::binary_search(fetch.switched_from_.begin(), fetch.switched_from_.end(), node))
		duplicate_counts_.after_switch++;
	else
		duplicate_counts_.from_search++;
}

// ---- pieces lost on the way

void FetchTable::set_loss_deadline(const ValueName &name, uint64_t deadline, int32_t sender)
{
	if (FetchState *fetch = find(name))
		set_loss_deadline(*fetch, deadline, true, sender);
}

void FetchTable::set_loss_deadline(FetchState &fetch, uint64_t deadline, bool covers_all_missing, int32_t sender)
{
	if (fetch.loss_deadline_ != 0 && fetch.loss_covers_all_missing_)
		return;
	fetch.loss_deadline_ = deadline;
	fetch.loss_covers_all_missing_ = covers_all_missing;
	fetch.lost_sender_ = sender;
	lower_next_loss_deadline(deadline);
}

void FetchTable::lower_next_loss_deadline(uint64_t deadline)
{
	next_loss_deadline_ = next_loss_deadline_ != 0 ? std::min(next_loss_deadline_, deadline) : deadline;
}

void FetchTable::make_lost_due(uint64_t now)
{
	if (!is_loss_due(now))
		return;
	next_loss_deadline_ = 0;
	for (auto &[name, fetch] : states_) {
		if (fetch.loss_deadline_ == 0)
			continue;
		if (fetch.loss_deadline_ <= now)
			make_due(fetch);
		else
			lower_next_loss_deadline(fetch.loss_deadline_);
	}
}

// ----

uint64_t FetchTable::memory_bytes() const
{
	uint64_t bytes = 0;
	for (const auto &[name, assembly] : assemblies_) {
		bytes += assembly.bytes.size();
		if (assembly.kept_parity)
			bytes += assembly.kept_parity->bytes.size();
	}
	return bytes;
}

std::string FetchTable::describe_waiting(uint64_t now) const
{
	std::string line;
	for (const auto &[name, fetch] : states_) {
		const double seconds = (double)(now - fetch.missing_since_) / 1e9;
		const std::string window = fetch.window_length_ != 0
			? std::format(", window {}+{}", fetch.window_offset_, fetch.window_length_)
			: "";
		line += std::format("; asks {} of {} (for {:.3f} s{})", name.str(), fetch.asked_node_, seconds, window);
	}
	for (const auto &[name, assembly] : assemblies_)
		if (assembly.missing_count != 0)
			line += std::format("; {} {} of {} pieces missing", name.str(), assembly.missing_count,
				assembly.arrived.size());
	return line;
}

}  // namespace protocol
