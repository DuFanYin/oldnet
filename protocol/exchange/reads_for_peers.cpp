#include "protocol/exchange/reads_for_peers.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace protocol {

double ReadsForPeers::range_held_s(double read_s, double sent_s, double retry_interval_s, double tick_s)
{
	const double kept_s = 2 * retry_interval_s + tick_s;
	if (tick_s <= 0)
		return read_s + sent_s + kept_s;
	// A scan at the moment the last piece leaves finds none waiting, and one at the moment the time is up finds
	// it not yet over.
	const double last_scan_while_sent_s = std::ceil((read_s + sent_s) / tick_s - 1) * tick_s;
	const double in_use_until_s = std::max(read_s, last_scan_while_sent_s);
	constexpr double rounding = 1e-9;
	return (std::floor((in_use_until_s + kept_s) / tick_s + rounding) + 1) * tick_s;
}

void ReadsForPeers::queue_read(const ValueName &name, Priority priority, Time now)
{
	if (started_.count({ priority, name }))
		return;
	const auto [queued_read, is_new] = queued_.try_emplace({ priority, name });
	queued_read->second.last_asked_at = now;
	if (!is_new)
		return;
	queued_read->second.order = ask_count_++;
	by_order_.emplace(std::pair{ priority, queued_read->second.order }, name);
}

bool ReadsForPeers::is_being_read(const ValueName &name, Priority priority) const
{
	return std::ranges::any_of(all_priorities, [&](Priority other) {
		const auto found = other <= priority ? started_.find({ other, name }) : started_.end();
		return found != started_.end() && !found->second.bytes;
	});
}

std::vector<std::map<ReadsForPeers::ReadKey, ReadsForPeers::StartedRead>::iterator> ReadsForPeers::unfinished_reads_of(
	const ValueName &name)
{
	std::vector<std::map<ReadKey, StartedRead>::iterator> reads;
	for (Priority priority : all_priorities) {
		const auto found = started_.find({ priority, name });
		if (found != started_.end() && !found->second.bytes)
			reads.push_back(found);
	}
	return reads;
}

void ReadsForPeers::finish_read(const ValueName &name, const SharedBytes &bytes, Time now)
{
	const auto reads = unfinished_reads_of(name);
	for (const auto &entry : reads) {
		auto &[key, read] = *entry;
		uint64_t &used_bytes = used_bytes_[key.first];
		used_bytes = used_bytes - bytes_while_read(key.first) + bytes->size() + value_overhead_bytes;
		read.bytes = share_with_own_count(bytes);
		read.last_used_at = now;
	}
	if (!reads.empty())
		arrived_values_.push_back(name);
}

void ReadsForPeers::fail_read(const ValueName &name)
{
	for (const auto &entry : unfinished_reads_of(name)) {
		const auto &[key, read] = *entry;
		used_bytes_[key.first] -= bytes_while_read(key.first);
		started_.erase(entry);
	}
}

SharedBytes ReadsForPeers::find_bytes(const ValueName &name, Priority priority) const
{
	const auto found = started_.find({ priority, name });
	return found != started_.end() ? found->second.bytes : nullptr;
}

bool ReadsForPeers::has_bytes(const ValueName &name) const
{
	return std::ranges::any_of(
		all_priorities, [&](Priority priority) { return find_bytes(name, priority) != nullptr; });
}

bool ReadsForPeers::is_waiting_for_room(Priority priority) const
{
	return !has_room(priority) && std::ranges::all_of(started_, [&](const auto &entry) {
		const auto &[key, read] = entry;
		return key.first != priority || (read.bytes && read.is_shared());
	});
}

void ReadsForPeers::record_provided(const ValueName &name, Priority priority, Time now)
{
	const auto found = started_.find({ priority, name });
	if (found == started_.end())
		return;
	found->second.was_provided = true;
	found->second.last_used_at = now;
}

void ReadsForPeers::drop_unused(Time now, Duration retention, Duration interval)
{
	if (scanned_at_.is_set() && now - scanned_at_ < interval)
		return;
	scanned_at_ = now;
	std::erase_if(started_, [&](auto &entry) {
		auto &[key, read] = entry;
		if (!read.bytes)
			return false;
		if (read.is_shared()) {
			read.last_used_at = now;
			return false;
		}
		const bool is_over = !read.was_provided || now - read.last_used_at > retention + interval;
		if (is_over)
			used_bytes_[key.first] -= read.bytes->size() + value_overhead_bytes;
		return is_over;
	});
}

uint64_t ReadsForPeers::memory_bytes() const
{
	uint64_t bytes = 0;
	for (const auto &[key, read] : started_)
		if (read.bytes)
			bytes += read.bytes->size();
	return bytes;
}

}  // namespace protocol
