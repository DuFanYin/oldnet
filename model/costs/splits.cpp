#include "model/costs/splits.h"

#include <algorithm>

#include "model/weights.h"

namespace model {

double allreduce_ms(const Speeds &v, int P, const AllreduceSpec &a, int T, bool handoff)
{
	return device::allreduce_ms_as_sent(v.net, v.delivery, P, (size_t)a.partial() * sizeof(float) * T,
					    (size_t)a.own * sizeof(float) * T, handoff);
}

double read_ms(const Speeds &v, uint64_t bytes)
{
	return v.gbs > 0 ? (double)bytes / (v.gbs * 1e6) : 0;
}

Splits choose_splits(const GgufModel &g, int P, const Speeds &v)
{
	if (P < 2)
		return {};
	Hparams hp;
	hp.load(g);
	// what a decode step of all the layers waits at their all-reduces, split so
	auto waits = [&](const Splits &sp) {
		double ms = 0;
		for (const AllreduceSpec &a : stage_plan(hp, P, sp, 0, hp.n_layer - 1, true).allreduces)
			ms += allreduce_ms(v, P, a, 1);
		return ms;
	};
	// what a node reads less of the weights sp splits that are whole unsplit: each whole less its largest rank's share
	auto saved = [&](const Splits &sp) {
		uint64_t b = 0;
		for (const auto &[name, ti] : g.tensors) {
			if (split_ranges(hp, name, P, sp, 0).dim < 0 || split_ranges(hp, name, P, {}, 0).dim >= 0)
				continue;
			uint64_t most = 0;
			for (int r = 0; r < P; r++)
				most = std::max(most, held_bytes(name, ti, split_ranges(hp, name, P, sp, r)));
			b += held_bytes(name, ti, {}) - most;
		}
		return b;
	};
	const Splits mixes{ .mixes = true }, ple{ .ple = true };
	const double whole = waits({});
	return { .mixes = read_ms(v, saved(mixes)) > waits(mixes) - whole, .ple = read_ms(v, saved(ple)) > waits(ple) - whole };
}

}	// namespace model
