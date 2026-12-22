#include "protocol/settings.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace protocol {

void derive_times(Settings &set, const device::NetworkSpec &net)
{
	set.ask_again_ms = 2 * net.trip_ms() + set.tick_ms;
	set.up_mbit = net.up_mbit;
	// what the link up sends in two round trips, in whole 64 KiB: a window asked again once half of it came keeps the
	// link busy
	const double kb = 2 * net.up_mbit * 1e3 / 8 * 2 * net.trip_ms() / 1e3;
	set.window_kb = std::max(64, 64 * (int)std::ceil(kb / 64));
}

bool set_setting(Settings &s, const std::string &name, const std::string &value)
{
	char *end = nullptr;
	const double v = std::strtod(value.c_str(), &end);
	if (value.empty() || *end)
		return false;
	struct D {
		const char *name;
		double *p;
	};
	struct I {
		const char *name;
		int *p;
	};
	for (const D &d : { D{ "tick_ms", &s.tick_ms }, D{ "poll_ms", &s.poll_ms }, D{ "failure_timeout_ms", &s.failure_timeout_ms },
			    D{ "ask_again_ms", &s.ask_again_ms }, D{ "up_mbit", &s.up_mbit } })
		if (name == d.name) {
			*d.p = v;
			return true;
		}
	for (const I &i : { I{ "retention_steps", &s.retention_steps }, I{ "steps_in_flight", &s.steps_in_flight },
			    I{ "chunk_len", &s.chunk_len }, I{ "n_ctx", &s.n_ctx }, I{ "checkpoint_every", &s.checkpoint_every },
			    I{ "attempts_most", &s.attempts_most }, I{ "order_asked", &s.order_asked },
			    I{ "requests_at_once", &s.requests_at_once },
			    I{ "requesters_heard", &s.requesters_heard }, I{ "window_kb", &s.window_kb }, I{ "range_kb", &s.range_kb } })
		if (name == i.name) {
			if (v != (double)(int)v)
				return false;
			*i.p = (int)v;
			return true;
		}
	return false;
}

}	// namespace protocol
