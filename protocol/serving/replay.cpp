// Replay: what a lane's run takes from its own logs and not from others. Filling: which names its stage's log lacks,
// from which step on, to take from the stage's other nodes.
#include "protocol/serving/run.h"

#include <algorithm>

namespace protocol {

// ---- replay: a step from its own log

bool Lane::of_log(const Name &n) const
{
	const int32_t q = res_.shard(), c = run_->kv.cache;
	if (q < 0 || c == NONE || n.step <= c || n.step > c + steps_asked_ahead)
		return false;
	const bool takes = n.kind == Kind::rows || Graph::taken_alike(n, stage());
	return takes && logged(env_.layout, q, n) && logs_.holder(n) != nullptr;
}

void Lane::read_from_log(const Name &n, const std::vector<char> &bytes)
{
	if (head() && run_->id.request == n.request && of_log(n) && !held(n))
		put(n, std::vector<char>(bytes));
}

// ---- what its storage has not written yet

int Lane::steps_unwritten(int32_t before) const
{
	int out = 0;
	for (const auto &[id, log] : logs_.all())
		out += log.steps_unwritten(id == LogId{ run_->id.request, stage() } ? before : INT32_MAX);
	return out;
}

// ---- filling its log from its stage's nodes

// Not the step's rows: no record says a log holds rows (Graph::holds), and they are asked, step by step, of a node that
// reads the tables. Not a token: no stage's log holds one.
std::vector<Name> Lane::log_takes(const Recipe &r) const
{
	std::vector<Name> out;
	const int g = stage();
	if (r.input && Graph::taken_alike(*r.input, g))
		out.push_back(*r.input);
	for (const Round &a : r.rounds)
		if (Graph::taken_alike(a.sum, g))
			out.push_back(a.sum);
	return out;
}

int32_t Lane::filled_from() const
{
	Run::Filled &f = run_->filled;
	if (f.stage != stage())
		f = Run::Filled{ stage(), 0 };
	const auto written = [&](const Name &n) {
		const Log *l = logs_.holder(n);
		return l && !l->puts(n);
	};
	for (; f.from < head()->steps.L(); f.from++) {
		const std::vector<Name> takes = log_takes(recipe(f.from));
		if (!std::all_of(takes.begin(), takes.end(), written))
			break;
	}
	return f.from;
}

// Nothing while its stage's logs are put no further than its own steps ask for: a node level with its stage fills
// nothing.
std::vector<Name> Lane::fill(int32_t through, int cells) const
{
	std::vector<Name> out;
	const Headers::Held *h = head();
	if (!on_shard() || !h)
		return out;
	const int32_t cache = run_->kv.cache;
	// the steps its own next steps ask for (needs): none while it computes none
	const int32_t asked_to = res_.loaded() == res_.shard() && cache != NONE ? cache + steps_asked_ahead : EMPTY;
	if (through <= asked_to)
		return out;
	const int32_t from = filled_from();
	const int at_once = cells - steps_unwritten(0);
	const int32_t to = std::min({ through, h->steps.L() - 1, from + at_once - 1 });
	for (int32_t i = std::max(from, asked_to + 1); i <= to; i++)
		for (const Name &n : log_takes(recipe(i)))
			if (!logs_.holder(n))
				out.push_back(n);
	return out;
}

std::vector<Name> Lane::log_reads() const
{
	std::vector<Name> out;
	const auto read = [&](const Name &n) {
		if (of_log(n) && !held(n) && !logs_.reads(n))
			out.push_back(n);
	};
	for (int32_t i = run_->kv.cache + 1; i <= run_->kv.cache + steps_asked_ahead && i < head()->steps.L(); i++) {
		const Recipe &r = recipe(i);
		for (const std::optional<Name> &n : { r.input, r.rows })
			if (n)
				read(*n);
		for (const Round &a : r.rounds)
			read(a.sum);
	}
	return out;
}

// Scanned only when its KV cache is another, or a step further: only then can a log hold what its memory lacks.
// Otherwise a value reaches both at once (put), a value of these steps is not dropped from memory (Graph::kept), and
// one being read for another node reaches the lane too as it is read (Node::input).
bool Lane::read_log()
{
	KvCache &kv = run_->kv;
	if (kv.log_read.is(kv.cache)) {
		verify_.check([&] { return log_reads().empty(); }, "a value of its log was to be read");
		return false;
	}
	kv.log_read.set(kv.cache);
	const std::vector<Name> reads = log_reads();
	for (const Name &n : reads)
		logs_.read(n, true, store_);
	return !reads.empty();
}

}	// namespace protocol
