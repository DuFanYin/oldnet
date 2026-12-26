#include "protocol/base/settings.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace protocol {

void derive_times(Settings &set, const device::NetworkSpec &net)
{
	set.ask_again_ms = 2 * net.trip_ms() + set.tick_ms;
	set.up_mbit = net.up_mbit;
	set.down_mbit = net.down_mbit;
}

Terms terms_of(const Settings &s, const ModelShape &model)
{
	Terms t;
	t.model = model;
	t.lanes = std::max(s.requests_at_once, 1);
	t.n_ctx = s.n_ctx;
	t.range_bytes = (uint64_t)s.range_kb * 1024;
	t.order_asked = s.order_asked;
	t.requesters_heard = s.requesters_heard;
	t.attempts_most = s.attempts_most;
	t.link = Link{ ms_ns(trip_ms(s)), s.up_mbit, s.loss, s.down_mbit };
	t.request = RequestTerms{ s.checkpoint_every };
	t.allreduce_slices = s.allreduce_slices != 0;
	t.checkpoint_copies = s.checkpoint_copies != 0;
	return t;
}

Switches switches_of(const Settings &s)
{
	return Switches{ s.asks_kept != 0, s.parity != 0, s.asked_once != 0, s.last_window_once != 0 };
}

Timing timing_of(const Settings &s)
{
	return Timing{ ms_ns(s.tick_ms), ms_ns(s.poll_ms), ms_ns(s.failure_timeout_ms), ms_ns(s.meet_ms) };
}

Timing timing_of(const Settings &s, int P, const Terms &t)
{
	Timing x = timing_of(s);
	x.step_up = (uint64_t)(step_up_most(P, t, s.chunk_len) * 8e3 / t.link.up_mbit);
	return x;
}

double step_up_bytes(int P, const Terms &t, int g, int tokens)
{
	const ModelShape::Stage &s = t.model.stages[(size_t)g];
	double up = 0;
	const auto add = [&](const AllreduceBytes &a, bool handoff) {
		const size_t own = a.own * (size_t)tokens, bytes = own + a.added * (size_t)tokens;
		if (bytes == 0)
			return;
		const bool slices = t.allreduce_slices && device::allreduce_in_slices(t.link.up_mbit, (double)t.link.trip_ns / 1e6, P, bytes, own, handoff);
		up += device::allreduce_load(P, bytes, slices, own, handoff).up;
	};
	for (const AllreduceBytes &a : s.allreduces)
		add(a, false);
	add(s.handoff, true);
	const int others = (int)t.model.stages.size() - 1;
	if (s.handed_bytes > 0)
		up += (double)(g < others ? device::wire_bytes(s.handed_bytes * (size_t)tokens) : (size_t)others * device::wire_bytes(s.handed_bytes));
	return up;
}

double step_up_most(int P, const Terms &t, int tokens)
{
	double most = 0;
	for (int g = 0; g < (int)t.model.stages.size(); g++)
		most = std::max(most, step_up_bytes(P, t, g, tokens));
	return most;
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
	for (const D &d : { D{ "tick_ms", &s.tick_ms }, D{ "poll_ms", &s.poll_ms }, D{ "meet_ms", &s.meet_ms }, D{ "failure_timeout_ms", &s.failure_timeout_ms },
			    D{ "ask_again_ms", &s.ask_again_ms }, D{ "up_mbit", &s.up_mbit }, D{ "down_mbit", &s.down_mbit }, D{ "loss", &s.loss } })
		if (name == d.name) {
			*d.p = v;
			return true;
		}
	for (const I &i : { I{ "chunk_len", &s.chunk_len }, I{ "n_ctx", &s.n_ctx }, I{ "checkpoint_every", &s.checkpoint_every },
			    I{ "attempts_most", &s.attempts_most }, I{ "asks_kept", &s.asks_kept }, I{ "allreduce_slices", &s.allreduce_slices }, I{ "parity", &s.parity }, I{ "asked_once", &s.asked_once }, I{ "last_window_once", &s.last_window_once },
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
