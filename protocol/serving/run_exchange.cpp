#include "protocol/serving/run_exchange.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <memory>
#include <utility>

#include "protocol/base/bytes.h"

namespace protocol {

Outside RunExchange::outside(const Here &h) const
{
	Outside o;
	o.now = h.now;
	o.role = h.role;
	for (const auto &[n, job] : out.jobs)
		if (n.kind == Kind::part)
			o.heads_asked.push_back(n.step);
	o.asked_changed = out.jobs_changed;
	o.log_heard = log_heard;
	return o;
}

// the head's part: what the last stage hands on, of the step; a step's rows: the step's tokens it lacks
std::vector<Name> RunExchange::made_of(const Name &n) const
{
	const RequestId &request = lane.told.request();
	std::vector<Name> out;
	if (n.kind == Kind::part)
		out.push_back(handed_name(request, lane.host.graph.LAST(), n.step));
	else if (n.kind == Kind::rows) {
		std::vector<int32_t> tokens, missing;
		lane.rows_tokens(n.at, n.step, tokens, &missing);
		for (int32_t j : missing)
			out.push_back(token_name(request, j));
	}
	return out;
}

// what it makes or reads for who asks: the head's part of its shard, a stage before the last; the tables' rows
bool RunExchange::makes_on_demand(const Name &n) const
{
	const Headers::Held *h = lane.head();
	const Residence &res = lane.host.res;
	switch (n.kind) {
	case Kind::part: return n.round == head_round && n.at == res.shard && !lane.host.layout.last_stage(res.shard) && h && n.step < h->steps.L();
	case Kind::rows: return h && res.tables.count(n.at) && n.step < h->steps.L();
	default: return false;
	}
}

// it is to have a value it lacks: it makes or reads it for who asks, or makes it as it goes on (by its own record)
bool RunExchange::will_have(const Name &n) const
{
	return makes_on_demand(n) || lane.host.graph.makes(lane.host.id, self, lane.rec, n);
}

Give::WillHave RunExchange::will_have_by() const
{
	return Give::WillHave{ self.shard, self.loaded, self.role, lane.head() != nullptr, lane.rec, 0, peers.roster.changes() };
	return Give::WillHave{ self.shard, self.loaded, lane.head() != nullptr, lane.rec, 0, lane.host.graph.changes() };
}

// a value's bytes to give, shared with the pieces of it that wait for the link up (Values::share: none copied); of a
// slice it does not hold, cut of the whole it holds (Lane::slice_held)
Values::Bytes RunExchange::to_give(const Name &n, Class) const
{
	if (!lane.run)
		return nullptr;
	if (Values::Bytes b = lane.host.headers.value(n))
		return b;
	if (Values::Bytes b = lane.run->values.share(n))
		return b;
	if (std::optional<std::vector<char>> cut = lane.slice_held(n))
		return std::make_shared<const std::vector<char>>(std::move(*cut));
	return nullptr;
}

// what it was asked to make for others and can: made, or its rows read; what it cannot make goes
void RunExchange::make()
{
	Lane &l = lane;
	const Host &host = l.host;
	const Residence &res = host.res;
	const Layout &layout = host.layout;
	const Graph &graph = host.graph;
	ComputeSide &cmp = host.cmp;
	NodeStorage &store = host.store;
	Run &run = *l.run;
	const Headers::Held *head = l.head();
	const RequestId &request = l.told.request();
	for (auto it = out.jobs.begin(); it != out.jobs.end();) {
		const Name &n = it->first;
		Job &s = it->second;
		bool keep = true;
		if (!s.making)
			switch (n.kind) {
			case Kind::part:	// the head's part of its shard, of the last stage's output
				if (n.round != head_round || n.at != res.shard || layout.last_stage(res.shard) || !head)
					keep = false;
				else if (!(heading.step != NONE && heading.epoch == res.epoch) && res.loaded == res.shard && res.loading < 0)
					if (const std::vector<char> *h = l.held(handed_name(request, graph.LAST(), n.step))) {
						const int32_t T = int_at(*h, 0);
						cmp.head(run.id, n.step, std::vector<char>(h->begin() + 4 + 4 * (long)T, h->end()));
						heading = Heading{ res.epoch, n.step };
					}
				break;
			case Kind::rows: {
				std::vector<int32_t> tokens;
				if (!res.tables.count(n.at) || !head)
					keep = false;
				else if (l.rows_tokens(n.at, n.step, tokens, nullptr)) {
					store.rows_read(run.id.no, n.at, n.step, head->steps.T(n.step), std::move(tokens));
					s.making = true;
					out.jobs_changed++;
				}
				break;
			}
			default: keep = false;
			}
		if (!keep)
			out.jobs_changed++;
		it = keep ? std::next(it) : out.jobs.erase(it);
	}
}

// The head's part its compute side made: of the shard whose weights made it, the one loaded in this load epoch,
// whatever shard the node is on by now (sent on to one it has yet to load, it is on that one already), and whatever
// became of its KV cache meanwhile
void RunExchange::head_made(int32_t step, std::vector<char> &&argmax, uint64_t now)
{
	if (heading.step == step)
		heading = Heading{};
	out.made(lane.run->values, part_name(lane.told.request(), lane.host.res.loaded, head_round, step), std::move(argmax), now);
}

void RunExchange::rows_read(int g, int32_t step, bool ok, std::vector<char> &&data, uint64_t now)
{
	if (ok)
		out.made(lane.run->values, rows_name(lane.told.request(), g, step), std::move(data), now);
	else
		out.not_made(lane.run->values, rows_name(lane.told.request(), g, step), &now);
}

std::string RunExchange::waits(uint64_t now) const
{
	const Run &r = *lane.run;
	std::string s = std::format("; request {}: cache {}", r.id.request.str(), r.kv.cache);
	if (const Headers::Held *h = lane.head(); h && !h->tokens.empty())
		s += std::format(", tokens of steps {} to {} ({})", h->tokens.begin()->first, h->tokens.rbegin()->first, h->tokens.size());
	if (r.kv.step)
		s += std::format(", step {} {}{}", r.kv.step->i, r.kv.step->running ? "running" : "waiting",
				 r.kv.step->waiting >= 0 ? std::format(" at all-reduce {}", r.kv.step->waiting) : "");
	return s + in.waits(now);
}

int32_t RunExchange::made_to(int stage) const
{
	const Headers::Held *h = lane.head();
	const int32_t tokens = std::max(lane.host.headers.lacks_from(lane.told.request()), lane.told.collected);	// (the first it lacks; the first no one said the requester has)
	return stage < 0 ? EMPTY : std::max(said_made[(size_t)stage], h && tokens >= h->steps.M() ? tokens - 1 : EMPTY);
}

void RunExchange::say_wants(const Sources &src, const std::vector<int32_t> &heard)
{
	for (const Name &n : std::exchange(lane.run->step_values_put, {}))
		src.expect_made_with(in, n);
	const Here &h = src.here;
	Run &run = *lane.run;
	says_made(h.shard, run.kv.cache);
	const auto hear = [&](int32_t x) {	// what is heard of node x is other
		src.log_says(far_, x, reading());
		if (const auto s = peers.ev.seen.find(x); s != peers.ev.seen.end() && s->second.said.told.request() == lane.told.request())
		if (const auto s = peers.ev.seen.find(x); s != peers.ev.seen.end() && s->second.said.request == lane.request) {
			says_made(s->second.self.shard, s->second.said.rec.cache);
			if (s->second.said.rec.prompt && lane.host.layout.is_node(x) && x != src.id)
				request_said_ = x;
		}
	};
	if (!key)	// it begins: what each says of its request
		for (const auto &[x, e] : peers.ev.seen)
			hear(x);
	else
		for (int32_t x : heard)
			hear(x);
	if (src.verify) {
		Far anew(lane.host.layout.G, lane.host.layout.N);
		for (const auto &[x, e] : peers.ev.seen)
			src.log_says(anew, x, reading());
		if (anew != far_) {
			src.net.log(std::format("node {}: how far it has it that the nodes' logs are is other than what they say", src.id));
			std::abort();
		}
	}
	log_heard = h.on_shard() ? far_.most(lane.host.layout.stage(h.shard)) : NONE;
	lane.fill_on(outside(h));
	const Key k{ lane.head() != nullptr, h.shard, lane.host.res.loaded, h.role, lane.told, run.kv.cache, run.kv.step ? run.kv.step->i : NONE,
	const Key k{ lane.head() != nullptr, lane.head() ? -1 : request_said_, h.shard, lane.host.res.loaded, lane.request, run.kv.cache, run.kv.step ? run.kv.step->i : NONE,
		     run.kv.step ? run.kv.step->waiting : -1, lane.summed(), out.jobs_changed, lane.host.graph.changes(),
		     lane.host.res.stored_changes, lane.fill(outside(h)) };
	const bool anew = !key || *key != k;
	key = k;
	src.say_wants(*this, wanted, anew, run.held_changed, std::exchange(in.noted, {}));
}

}	// namespace protocol
