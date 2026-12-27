#include "protocol/exchange/of_run.h"

namespace protocol {

void OfRun::hear(const Env &env, const Verifier &verify, const Evidence &ev, const RequestId &request, int32_t shard, int32_t cache, uint64_t now,
		 const std::vector<int32_t> &heard)
{
	made.says(env.layout, shard, cache);
	const auto hear_of = [&](int32_t x) {
		log_says(env, ev, now, far, x, &request);
		if (const auto s = ev.seen.find(x); s != ev.seen.end() && s->second.said.request == request) {
			made.says(env.layout, s->second.self.shard, s->second.said.rec.cache);
			if (s->second.said.rec.prompt && env.layout.is_node(x) && x != env.id)
				request_said = x;
		}
	};
	if (!begun_)	// it begins: what each says of its request
		for (const auto &[x, e] : ev.seen)
			hear_of(x);
	else
		for (int32_t x : heard)
			hear_of(x);
	begun_ = true;
	verify.check(
		[&] {
			Far anew(env.layout.G, env.layout.N);
			for (const auto &[x, e] : ev.seen)
				log_says(env, ev, now, anew, x, &request);
			return anew == far;
		},
		"how far it has it that the nodes' logs are is other than what they say");
	log_heard = shard >= 0 ? far.most(env.layout.stage(shard)) : NONE;
}

}	// namespace protocol
