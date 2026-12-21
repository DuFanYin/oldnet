// What this node heard from each node and coordinator, and sent them (contacts.h).
#include "protocol/node/membership/contacts.h"

#include <algorithm>


namespace protocol {

const Contact &Contacts::of(int n) const
{
	static const Contact none;
	if (layout.is_node(n))
		return nodes[n];
	auto it = others_.find(n);
	return it != others_.end() ? it->second : none;
}

bool Contacts::hears(int n, uint64_t now) const
{
	if (layout.is_node(n))
		return nodes[n].hears(set, now);
	auto it = others_.find(n);
	return it != others_.end() && it->second.hears(set, now);
}

void Contacts::heard_from(const ReturnPath &from, bool heard_you, uint64_t now)
{
	const int n = from.src;
	if (!layout.is_node(n)) {
		others_[n].heard_from(set, now, from.straight(), heard_you, from.via);
		return;
	}
	nodes[n].heard_from(set, now, from.straight(), heard_you, from.via);
	if (asked_at[n]) {
		due.erase({ asked_at[n], n });
		asked_at[n] = 0;
	}
	if (alive_[n] != present) {
		if (alive_[n] == failed && log)
			log->transition("HeardAgain", 0, 0, "of={}", n);
		alive_[n] = present;
		version_++;
	}
}

void Contacts::judge(uint64_t now)
{
	while (!due.empty() && now - due.begin()->first > ms_ns(set.failure_timeout_ms)) {
		const int n = due.begin()->second;
		due.erase(due.begin());
		asked_at[n] = 0;
		alive_[n] = failed;
		version_++;
		if (log)
			log->transition("DeclareFailed", 0, 0, "of={}", n);
	}
}

void Contacts::sent_to(int n, uint64_t now)
{
	if (!layout.is_node(n)) {
		if (auto it = others_.find(n); it != others_.end())
			it->second.sent_to(now);
		return;
	}
	nodes[n].sent_to(now);
	if (!in_sending[n]) {
		in_sending[n] = 1;
		sending.push_back(n);
	}
}

void Contacts::asked(int n, bool directly, uint64_t now)
{
	if (!layout.is_node(n)) {
		if (auto it = others_.find(n); it != others_.end() && directly)
			it->second.asked(now);
		return;
	}
	if (directly)
		nodes[n].asked(now);
	if (alive_[n] == present && !asked_at[n]) {
		asked_at[n] = now;
		due.insert({ now, n });
	}
}

bool Contacts::relay_due(int n, uint64_t now)
{
	return (layout.is_node(n) ? nodes[n] : others_[n]).relay_due(set, now);
}

std::vector<int> Contacts::probes_due(const std::vector<int> &mates, uint64_t now)
{
	const uint64_t period = ms_ns(set.poll_ms);
	std::erase_if(sending, [&](int x) {
		const bool old = now - nodes[x].sent > period;
		if (old)
			in_sending[x] = 0;
		return old;
	});
	std::vector<int> out;
	auto silent = [&](int x) { return layout.is_node(x) && alive(x) && !asked_at[x] && now - nodes[x].heard >= 2 * period; };
	for (int x : sending)
		if (silent(x))
			out.push_back(x);
	for (int x : mates)
		if (silent(x))
			out.push_back(x);
	for (const auto &[t, x] : due) {
		if (now - t < period)
			break;
		if (probed_at[x] < t)
			out.push_back(x);
	}
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	for (int x : out)
		probed_at[x] = now;
	return out;
}

void Contacts::expire_others(uint64_t now)
{
	std::erase_if(others_, [&](const auto &e) { return now - e.second.heard > s_ns(set.expire_s); });
}

}	// namespace protocol
