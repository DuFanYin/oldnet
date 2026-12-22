#include "protocol/settings.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace protocol {

void derive_times(Settings &set, const device::NetworkSpec &net)
{
	set.ask_again_ms = 2 * net.trip_ms() + set.tick_ms;
	set.up_mbit = net.up_mbit;
}

Terms terms_of(const Settings &s)
{
	Terms t;
	t.lanes = std::max(s.requests_at_once, 1);
	t.n_ctx = s.n_ctx;
	t.range_bytes = (uint64_t)s.range_kb * 1024;
	t.order_asked = s.order_asked;
	t.requesters_heard = s.requesters_heard;
	t.attempts_most = s.attempts_most;
	t.link = Link{ ms_ns(trip_ms(s)), s.up_mbit, s.loss };
	t.request = RequestTerms{ s.retention_steps, s.steps_in_flight, s.checkpoint_every };
	return t;
}

Switches switches_of(const Settings &s)
{
	return Switches{ s.catch_up != 0, s.asks_kept != 0, s.allreduce_slices != 0, s.parity != 0, s.asked_once != 0, s.last_window_once != 0, s.checkpoint_copies != 0 };
}

Timing timing_of(const Settings &s)
{
	return Timing{ ms_ns(s.tick_ms), ms_ns(s.poll_ms), ms_ns(s.failure_timeout_ms) };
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
			    D{ "ask_again_ms", &s.ask_again_ms }, D{ "up_mbit", &s.up_mbit }, D{ "loss", &s.loss } })
		if (name == d.name) {
			*d.p = v;
			return true;
		}
	for (const I &i : { I{ "retention_steps", &s.retention_steps }, I{ "steps_in_flight", &s.steps_in_flight },
			    I{ "chunk_len", &s.chunk_len }, I{ "n_ctx", &s.n_ctx }, I{ "checkpoint_every", &s.checkpoint_every },
			    I{ "attempts_most", &s.attempts_most }, I{ "catch_up", &s.catch_up }, I{ "asks_kept", &s.asks_kept }, I{ "allreduce_slices", &s.allreduce_slices }, I{ "sent_twice", &s.sent_twice },
			    I{ "attempts_most", &s.attempts_most }, I{ "catch_up", &s.catch_up }, I{ "asks_kept", &s.asks_kept }, I{ "allreduce_slices", &s.allreduce_slices }, I{ "parity", &s.parity }, I{ "asked_once", &s.asked_once }, I{ "last_window_once", &s.last_window_once },
			    I{ "checkpoint_copies", &s.checkpoint_copies }, I{ "order_asked", &s.order_asked },
			    I{ "requests_at_once", &s.requests_at_once },
			    I{ "requesters_heard", &s.requesters_heard }, I{ "range_kb", &s.range_kb }, I{ "verify", &s.verify } })
		if (name == i.name) {
			if (v != (double)(int)v)
				return false;
			*i.p = (int)v;
			return true;
		}
	return false;
}

}	// namespace protocol
