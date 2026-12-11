#include "protocol/layout.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>

Layout ring_layout(int G, int P, int N, int c, int leaf_size)
{
	Layout lay;
	lay.G = G;
	lay.P = P;
	lay.S = G * P;
	lay.N = N;
	lay.store = c;
	lay.store_cap = c + 2;
	lay.stores.resize(N);
	lay.leaf.resize(N);
	for (int n = 0; n < N; n++) {
		for (int j = 0; j < c; j++)
			lay.stores[n].insert((n % lay.S + j) % lay.S);
		lay.leaf[n] = leaf_size > 0 ? n / leaf_size : 0;
	}
	return lay;
}

void stage_switches(Layout &lay, int k)
{
	for (int n = 0; n < lay.N; n++)
		lay.leaf[n] = lay.stage(lay.home(n)) / std::max(k, 1);
}

bool set_setting(Settings &s, const std::string &name, const std::string &value)
{
	char *end = nullptr;
	const double v = strtod(value.c_str(), &end);
	const bool num = !value.empty() && *end == 0;
	const bool b = value == "1" || value == "true" || value == "on";
	const bool sw = b || value == "0" || value == "false" || value == "off";
	struct D {
		const char *n;
		double *p;
	};
	struct I {
		const char *n;
		int *p;
	};
	struct B {
		const char *n;
		bool *p;
	};
	for (const D &d : { D{ "poll_ms", &s.poll_ms }, D{ "partial_timeout_ms", &s.partial_timeout_ms }, D{ "wait_in_ms", &s.wait_in_ms },
			    D{ "gone_ms", &s.gone_ms }, D{ "trip_ms", &s.trip_ms }, D{ "expire_s", &s.expire_s },
			    D{ "link_mbit", &s.link_mbit }, D{ "trip_mbit", &s.trip_mbit }, D{ "tick_ms", &s.tick_ms },
			    D{ "load_retry_ms", &s.load_retry_ms } })
		if (name == d.n) {
			if (!num)
				return false;
			*d.p = v;
			return true;
		}
	for (const I &d : { I{ "steps_kept", &s.steps_kept }, I{ "steps_in_flight", &s.steps_in_flight },
			    I{ "chunks_kept", &s.chunks_kept }, I{ "chunks_in_flight", &s.chunks_in_flight },
			    I{ "chunk_len", &s.chunk_len }, I{ "ahead_kb", &s.ahead_kb }, I{ "pushers", &s.pushers },
			    I{ "relays", &s.relays }, I{ "checkpoint_every", &s.checkpoint_every }, I{ "n_pre", &s.n_pre },
			    I{ "partial_bytes", &s.partial_bytes }, I{ "hidden_bytes", &s.hidden_bytes },
			    I{ "datagram_max", &s.datagram_max }, I{ "multicast_max", &s.multicast_max }, I{ "ctx", &s.ctx } })
		if (name == d.n) {
			if (!num || v != std::trunc(v) || v < INT_MIN || v > INT_MAX)
				return false;
			*d.p = (int)v;
			return true;
		}
	for (const B &d : { B{ "state_transfer", &s.state_transfer }, B{ "relay", &s.relay }, B{ "guard", &s.guard },
			    B{ "keep_far", &s.keep_far }, B{ "push_there", &s.push_there }, B{ "relay_direct", &s.relay_direct },
			    B{ "relay_heard", &s.relay_heard } })
		if (name == d.n) {
			if (!sw)
				return false;
			*d.p = b;
			return true;
		}
	return false;
}

Division::Division(int m_, int chunk_len_) : m(m_), chunk_len(std::max(2, chunk_len_))
{
	const int piece = 512;
	for (int p = 0; p < m; p += piece) {
		const int n = std::min(piece, m - p);
		for (int s = 0; s < n;) {
			int t = std::min(chunk_len, n - s);
			if (n - s - t == 1)	// would leave one token alone: it goes with this chunk's last
				t = t > 2 ? t - 1 : t + 1;
			start.push_back(p + s);
			s += t;
		}
	}
	start.push_back(m);
}
