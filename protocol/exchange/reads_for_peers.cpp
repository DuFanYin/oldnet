#include "protocol/exchange/reads_for_peers.h"

#include <memory>

namespace protocol {

void ReadsForPeers::request_read(const ValueName &name, Priority priority, uint64_t now)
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

std::vector<std::map<ReadsForPeers::ReadKey, ReadsForPeers::StartedRead>::iterator> ReadsForPeers::unfinished_reads_of(
	const ValueName &name)
{
	std::vector<std::map<ReadKey, StartedRead>::iterator> reads;
	for (Priority priority : { Priority::step, Priority::background, Priority::extra_copy }) {
		const auto found = started_.find({ priority, name });
		if (found != started_.end() && !found->second.bytes)
			reads.push_back(found);
	}
	return reads;
}

void ReadsForPeers::finish_read(const ValueName &name, const Bytes &bytes, uint64_t now)
{
	const auto reads = unfinished_reads_of(name);
	for (const auto &entry : reads) {
		auto &[key, read] = *entry;
		uint64_t &used_bytes = used_bytes_[(size_t)key.first];
		used_bytes = used_bytes - max_value_bytes_ + bytes->size() + value_overhead_bytes;
		// An alias with a use count of its own, which shows who still shares this copy.
		read.bytes = Bytes(bytes.get(), [bytes](const std::vector<char> *) {});
		read.last_used_at = now;
	}
	if (!reads.empty())
		arrived_values_.push_back(name);
}

void ReadsForPeers::fail_read(const ValueName &name)
{
	for (const auto &entry : unfinished_reads_of(name)) {
		const auto &[key, read] = *entry;
		used_bytes_[(size_t)key.first] -= max_value_bytes_;
		started_.erase(entry);
	}
}

RunValues::Bytes ReadsForPeers::find_bytes(const ValueName &name, Priority priority) const
{
	const auto found = started_.find({ priority, name });
	return found != started_.end() ? found->second.bytes : nullptr;
}

bool ReadsForPeers::has_bytes(const ValueName &name) const
{
	return find_bytes(name, Priority::step) || find_bytes(name, Priority::background) ||
		find_bytes(name, Priority::extra_copy);
}

void ReadsForPeers::record_provided(const ValueName &name, Priority priority, uint64_t now)
{
	const auto found = started_.find({ priority, name });
	if (found == started_.end())
		return;
	found->second.was_provided = true;
	found->second.last_used_at = now;
}

void ReadsForPeers::drop_unused(uint64_t now, uint64_t retention, uint64_t interval)
{
	if (scanned_at_ != 0 && now - scanned_at_ < interval)
		return;
	scanned_at_ = now;
	std::erase_if(started_, [&](auto &entry) {
		auto &[key, read] = entry;
		if (!read.bytes)
			return false;
		// Somebody else shares the bytes: a piece waits on the uplink.
		const bool is_being_sent = read.bytes.use_count() > 1;
		if (is_being_sent) {
			read.last_used_at = now;
			return false;
		}
		const bool is_over = !read.was_provided || now - read.last_used_at > retention + interval;
		if (is_over)
			used_bytes_[(size_t)key.first] -= read.bytes->size() + value_overhead_bytes;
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
