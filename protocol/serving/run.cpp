// A request's run on a node, in a lane (protocol/serving/run.h): the values it holds, its KV cache, a step at a time,
// as if the request were alone. A step and the compute side's answers are in step.cpp, what it replays of its logs in
// replay.cpp.
#include "protocol/serving/run.h"

#include <algorithm>
#include <format>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// ---- the lane is told, and acts

bool Lane::tell(const std::optional<RequestId> &r)
{
	if (r.value_or(RequestId{}) == request)
		return false;
	if (run) {
		drop_kv_cache();	// (its KV cache first, where one is let go of; then the run, with what else is done for it)
		cmp.run_over(run->id.no);
	}
	run.reset();
	rec = LaneRecord{};
	request = r.value_or(RequestId{});
	if (r)
		run.emplace(RunId{ ++run_counter, request }, ++version_counter, changes);
	headers.compute(r);
	return true;
}

// precondition: the node is on a shard, with its weights loaded
bool Lane::next(std::optional<Name> &rows_lacked)
{
	if (run->kv.cache == NONE) {			// the empty KV cache: the compute side begins at position 0
		run->kv.cache = EMPTY;
		return true;
	}
	if (read_log())					// spec: Replay
		return true;
	if (resume_step())				// the all-reduce a step waits at
		return true;
	return compute_step(rows_lacked);		// spec: TakeInput, Finish
}

// What it says of the lane: the request and the tokens it has, its KV cache, the step it computes, and how far its
// stage's log is put. By these alone a step value is held by the record (Graph::holds): it is in that log, or is of the
// step it computes.
LaneRecord Lane::record() const
{
	LaneRecord r;
	if (!run)
		return r;
	r.tokens = headers.lacks_from(request);
	r.prompt = headers.holds(request_name(request));
	const KvCache &kv = run->kv;
	r.cache = kv.cache;
	r.log_to = log_to();
	if (kv.step)
		r.step = kv.step->i;
	return r;
}

// Drops its KV cache: the node leaves the shard, loads weights, is given another request, or the compute side lost it.
// What was made with it stays, in its stage's log.
void Lane::drop_kv_cache()
{
	cmp.drop_kv_cache(run->id.no);
	run->kv = KvCache(++version_counter);
}

// ---- its values (Values: what it holds whole)

const std::vector<char> *Lane::held(const Name &n) const { return run ? run->values.get(n) : nullptr; }

std::string Lane::waits() const
{
	const Run &r = *run;
	std::string s = std::format("; request {}: cache {}", r.id.request.str(), r.kv.cache);
	if (const Headers::Held *h = head(); h && !h->tokens.empty())
		s += std::format(", tokens of steps {} to {} ({})", h->tokens.begin()->first, h->tokens.rbegin()->first, h->tokens.size());
	if (r.kv.step)
		s += std::format(", step {} {}{}", r.kv.step->i, r.kv.step->running ? "running" : "waiting",
				 r.kv.step->waiting >= 0 ? std::format(" at all-reduce {}", r.kv.step->waiting) : "");
	return s;
}

bool Lane::has(const Name &n) const
{
	return n.kind == Kind::request || n.kind == Kind::token ? run && headers.in_memory(n) : held(n) != nullptr;
}

AllreduceBytes Lane::round_bytes(int sg, uint8_t j, int32_t i) const
{
	AllreduceBytes a;
	if (j == handoff_round)
		a = env.graph.shape(sg).handoff;
	else if (const std::vector<AllreduceBytes> &b = env.graph.shape(sg).allreduces; j < b.size())
		a = b[j];
	const Headers::Held *h = head();
	const size_t T = h && i < h->steps.L() ? (size_t)h->steps.T(i) : 0;
	return AllreduceBytes{ a.own * T, a.added * T };
}

const Recipe &Lane::recipe(int32_t i) const
{
	std::map<int32_t, Recipe> &kept = run->recipes;
	if (run->recipes_by.changed({ res.shard, res.epoch, res.stored_changes }))
		kept.clear();
	const auto now = [&] { return env.graph.recipe(request, head()->steps, res.shard, env.id, res.as_loaded(), i); };
	auto it = kept.find(i);
	if (it == kept.end()) {
		const int32_t cache = run->kv.cache;
		std::erase_if(kept, [&](const auto &x) { return x.first < filled_from() && (x.first <= cache || x.first > cache + steps_asked_ahead); });
		it = kept.emplace(i, now()).first;
	} else
		verify.check([&] { return it->second == now(); }, [&] { return std::format("the recipe it kept of step {} is not the step's", i); });
	return it->second;
}

// A value of the lane's request comes to be held: made here, or received whole from another node. The request itself
// and a token go to its header; anything else is a step value, and is recorded in Changes::put.
void Lane::put(const Name &n, std::vector<char> &&bytes)
{
	Run &run = *this->run;
	switch (n.kind) {
	case Kind::request:
	case Kind::token: headers.put(n, std::move(bytes)); return;
	case Kind::handed:	// a malformed one is not held, so whoever reads a held one need not check it
		if (Handed h; !decode_handed(bytes, h))
			return;
		[[fallthrough]];
	default:
		run.values.put(n, std::move(bytes), Values::Kept::step);
		changes.put.push_back(n);
		log(n);
		return;
	}
}

// If its stage's log records n (logged), n is put to the storage as soon as it is held, its bytes shared (Log::put:
// once).
void Lane::log(const Name &n)
{
	const int32_t q = res.shard;
	if (q < 0 || !logged(env.layout, q, n))
		return;
	logs.put(LogId{ run->id.request, env.layout.stage(q) }, n, run->values.share(n), store);
}

LogTo Lane::log_to() const
{
	const int32_t q = res.shard;
	const Headers::Held *h = head();
	if (q < 0 || !h)
		return {};
	Log *log = logs.find(LogId{ run->id.request, env.layout.stage(q) });
	if (!log)
		return {};
	// A step's rows are judged by what the storage holds now (said), not as the weights were loaded (as_loaded):
	// tables that arrived since are read from the storage, and what the storage has is not logged besides.
	return log->to(q, Cell{ { q, res.stored_changes }, [&](int32_t i) -> std::optional<std::vector<Name>> {
				       if (i >= h->steps.L())
					       return std::nullopt;
				       return logged_of(env.layout, q, env.graph.recipe(run->id.request, h->steps, q, env.id, res.said(), i));
			       } },
		       verify);
}

std::vector<int32_t> Lane::step_tokens(int32_t i) const
{
	const Headers::Held *h = head();
	std::vector<int32_t> out;
	if (!h)
		return out;
	if (i < h->steps.M()) {
		for (int p = h->steps.start[(size_t)i]; p < h->steps.start[(size_t)i + 1]; p++)
			out.push_back(h->req.prompt[(size_t)p]);
		return out;
	}
	if (auto it = h->tokens.find(i - 1); it != h->tokens.end())
		out.push_back(it->second);
	return out;
}

// The tokens that step i's rows of stage g's tables are made from: those before the step that its rows need
// (rows_history in the model's shape), then the step's own. A position past the prompt is the token of a step (the
// first: step M - 1's).
bool Lane::rows_tokens(int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const
{
	const Headers::Held *head = this->head();
	if (!head)
		return false;
	const int m = (int)head->req.prompt.size();
	const int pos = head->steps.pos(i);
	const int h = std::min(env.graph.shape(g).rows_history, pos);
	bool ok = true;
	for (int p = pos - h; p < head->steps.end(i); p++) {
		if (p < m) {
			out.push_back(head->req.prompt[(size_t)p]);
			continue;
		}
		const int32_t s = head->steps.M() - 1 + (p - m);
		if (auto it = head->tokens.find(s); it != head->tokens.end())
			out.push_back(it->second);
		else {
			ok = false;
			if (missing)
				missing->push_back(s);
		}
	}
	return ok;
}

void Lane::retain(const std::vector<int32_t> &heads_asked, uint64_t jobs_changed)
{
	Values &values = run->values;
	// Whether a step value goes depends only on this key, which includes which values are held: so the values are
	// scanned only when the key differs from last time.
	const auto by = [&] { return Run::Retained{ res.shard, run->kv.cache, values.count(), jobs_changed }; };
	const auto step_goes = [&](const Name &n, const Values::Held &h) { return memory_goes(heads_asked, n, h); };
	if (!run->retained.is(by()))
		values.drop(step_goes);
	else
		verify.check(
			[&] { return std::none_of(values.that_go().begin(), values.that_go().end(), [&](const auto &kv) { return step_goes(kv.first, kv.second); }); },
			"a step's value it holds was to go");
	run->retained.set(by());	// the key after the drop: Values::count has moved
}

bool Lane::memory_goes(const std::vector<int32_t> &heads_asked, const Name &n, const Values::Held &h) const
{
	if (h.kept != Values::Kept::step)
		return false;
	// what a head's part it is making for an asker is made from (taken from that asker) stays until the part is
	// made
	if (n.kind == Kind::handed && n.at == env.graph.LAST() && std::find(heads_asked.begin(), heads_asked.end(), n.step) != heads_asked.end())
		return false;
	return !env.graph.kept(n, res.shard, run->kv.cache, [&](const Name &m) { return held(m) != nullptr; });
}

void Lane::put_made(const Name &n, std::vector<char> &&bytes, uint64_t at)
{
	run->values.put(n, std::move(bytes), Values::Kept::asked, at);
	run->made_since.note(at);
}

void Lane::drop_made(uint64_t now, uint64_t timeout)
{
	Values &values = run->values;
	const auto goes = [&](const Name &, const Values::Held &h) { return h.kept == Values::Kept::asked && now - h.used > timeout; };
	const auto none_goes = [&] { return std::none_of(values.that_go().begin(), values.that_go().end(), [&](const auto &kv) { return goes(kv.first, kv.second); }); };
	if (!run->made_since.due(now, timeout, verify, none_goes, "what it made for others was to be looked at"))
		return;
	values.drop(goes);
	uint64_t earliest = no_time;
	for (const auto &[n, h] : values.that_go())
		if (h.kept == Values::Kept::asked)
			earliest = std::min(earliest, h.used);
	run->made_since.looked(earliest);
}

// Sampling at each settle is enough: the compute side answers through an input of its own, so no stop passes unseen
// between two settles.
void Lane::note_stopped(uint64_t now)
{
	KvCache &kv = run->kv;
	if (kv.step && kv.step->running)
		kv.stopped_at = 0;
	else if (kv.stopped_at == 0)
		kv.stopped_at = now;
}

// ---- what the runs hold at most

RequestValues step_values(const Layout &layout, int tokens, const ValueBytes &b)
{
	const uint64_t C = (uint64_t)std::max(tokens, 1), layer = (uint64_t)std::max(b.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && layout.P > 1 ? b.handoff : 0;
	RequestValues v;
	// the sums of its all-reduces; its input from the stage before and its own output; the sum of the stage
	// before's handoff and its own part of its handoff, which the next stage sums; the rows it reads; the token
	v.kept_layer = C * b.sums + layer * value_held;
	v.kept_ple = C * b.ple_sum + value_held;
	v.kept = C * (2 * b.hand + 2 * handoff + b.rows) + 4 + 6 * value_held;
	return v;
}

RequestValues request_values_most(const Layout &layout, const Terms &t, int tokens, const ValueBytes &b)
{
	const uint64_t steps = (uint64_t)steps_held_most(t.link);	// each a chunk of C tokens at most
	const uint64_t C = (uint64_t)std::max(tokens, 1), P = (uint64_t)layout.P, layer = (uint64_t)std::max(b.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && P > 1 ? b.handoff : 0;
	RequestValues v = step_values(layout, tokens, b);
	for (uint64_t *x : { &v.kept_layer, &v.kept_ple, &v.kept })
		*x *= steps;
	// In flight, for the step it computes: its own part of each all-reduce, kept until its KV cache is past the
	// step (each no larger than its sum); for the all-reduce under way, the other shards' parts (or the P parts of
	// the stage before's handoff) as they arrive, and in slices those of its slice and the other slices of the sum;
	// the head's argmaxes. For each value that arrives, at most one parity kept of it, a piece's bytes
	// (Assembly::parity).
	v.flight_layer = C * b.sums + layer * value_held;
	v.flight_ple = C * b.ple_sum + value_held;
	if (P > 1)
		v.flight += std::max((P - 1) * C * b.partial_most, P * C * handoff) + 2 * C * b.partial_most + 3 * P * (value_held + piece_bytes);
	v.flight += 2 * (uint64_t)layout.S * 8 + 2 * (value_held + piece_bytes);
	return v;
}

}	// namespace protocol
