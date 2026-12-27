#include "runtime/emulated/network.h"

#include <algorithm>
#include <utility>

using namespace device;

namespace runtime {

void EmulatedNetwork::send(int to, std::vector<char> &&bytes)
{
	Held datagram{ core_.charge_datagram_out(), to, std::move(bytes) };
	const uint64_t now = device_ns();
	if (held_.empty() && datagram.sent_at <= now + release_early) {
		go_on(std::move(datagram), now);
		return;
	}
	held_bytes_ += datagram.bytes.size();
	held_.push_back(std::move(datagram));
	core_.counts.core_held++;
	core_.counts.core_held_most_bytes = std::max<uint64_t>(core_.counts.core_held_most_bytes, held_bytes_);
	if (held_.size() == 1)
		release_later();
}

void EmulatedNetwork::go_on(Held &&datagram, uint64_t now)
{
	if (now > datagram.sent_at)
		core_.record_late_datagram(datagram.sent_at, now);
	network_.send(datagram.to, std::move(datagram.bytes));
}

void EmulatedNetwork::release_later()
{
	loop_.at(held_.front().sent_at - release_early, [this] {
		const uint64_t now = device_ns();
		while (!held_.empty() && held_.front().sent_at <= now + release_early) {
			held_bytes_ -= held_.front().bytes.size();
			go_on(std::move(held_.front()), now);
			held_.pop_front();
		}
		if (!held_.empty())
			release_later();
	});
}

}  // namespace runtime
