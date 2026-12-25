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
	const Host &host = lane.host;
	Outside o;
	o.now = h.now;
	o.role = h.role;
	o.leaving = h.leaving;
	const int32_t cache = lane.run->work.kv.cache;
	o.kv_cache_asked = cache >= 0 && out.awaited.count(snapshot_name(lane.told.request(), host.res.shard, cache)) > 0;
	o.checkpoint_waits = std::any_of(out.jobs.begin(), out.jobs.end(), [](const auto &kv) { return kv.first.kind == Kind::snapshot && !kv.second.making; });
	if (host.switches.catch_up && h.on_shard() && !lane.goes_on()) {
		for (int32_t y : host.graph.nodes_on(host.res.shard))
			if (const Entry *e = y == host.id ? nullptr : peers.ev.fresh_entry(y, h.now))
				if (const LaneRecord *r = peers.ev.fresh_record(y, lane.k, lane.told.admission, h.now))
					o.mates.push_back(Mate{ y, &e->self, r });
		for (const auto &[n, s] : in.coming)
			if (n.kind == Kind::snapshot && n.at == host.res.shard)
				o.coming.emplace_back(n.step, (uint64_t)s.missing * piece_bytes);
	}
	return o;
}

// the KV cache it is to take, unless it holds its snapshot or its storage does; the checkpoint copy it is to have next
std::optional<Name> RunExchange::named(const Need &g, const Here &h) const
{
	const int32_t q = lane.host.res.shard;
	switch (g.of) {
	case Need::Of::copies: return lane.copy_wanted(outside(h));
	case Need::Of::kv_cache:
		if (const int32_t c = lane.kv_cache_to_take(outside(h)).step; c >= 0 && !lane.snapshot_held(q, c) && !lane.stores(q, c))
			return snapshot_name(lane.told.request(), q, c);
		return std::nullopt;
	default: return std::nullopt;
	}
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

// what it makes or reads for who asks: the head's part of its shard, a stage before the last; the tables' rows; a
// checkpoint its storage holds (written or not)
bool RunExchange::makes_on_demand(const Name &n) const
{
	const Run &run = *lane.run;
	const Residence &res = lane.host.res;
	switch (n.kind) {
	case Kind::part: return n.round == head_round && n.at == res.shard && !lane.host.layout.last_stage(res.shard) && run.req && n.step < run.steps.L();
	case Kind::rows: return run.req && res.tables.count(n.at) && n.step < run.steps.L();
	case Kind::snapshot: return lane.read_back(n);
	default: return false;
	}
}

// it is to have a value it lacks: it makes or reads it for who asks, or makes it as it goes on (by its own record)
bool RunExchange::will_have(const Name &n) const
{
	return makes_on_demand(n) || lane.host.graph.makes(lane.host.id, self, lane.rec, lane.told, lane.terms.retention_steps, n);
}

Give::WillHave RunExchange::will_have_by() const
{
	return Give::WillHave{ self.shard, self.loaded, self.role, lane.run->req.has_value(), lane.rec, lane.told, lane.run->cps.changes(), peers.placed };
}

// a value's bytes to give, shared with the pieces of it that wait for the link up (Values::share: none copied); of a
// slice it does not hold, cut of the whole it holds (Lane::slice_held)
Values::Bytes RunExchange::to_give(const Name &n) const
{
	if (!lane.run)
		return nullptr;
	if (Values::Bytes b = lane.run->holding(n).share(lane.name_held(n)))
		return b;
	if (std::optional<std::vector<char>> cut = lane.slice_held(n))
		return std::make_shared<const std::vector<char>>(std::move(*cut));
	return nullptr;
}

// what it was asked to make for others and can: made, or read of its storage; what it cannot make goes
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
	const RequestId &request = l.told.request();
	for (auto it = out.jobs.begin(); it != out.jobs.end();) {
		const Name &n = it->first;
		Job &s = it->second;
		bool keep = true;
		if (!s.making)
			switch (n.kind) {
			case Kind::part:	// the head's part of its shard, of the last stage's output
				if (n.round != head_round || n.at != res.shard || layout.last_stage(res.shard) || !run.req)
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
				if (!res.tables.count(n.at) || !run.req)
					keep = false;
				else if (l.rows_tokens(n.at, n.step, tokens, nullptr)) {
					store.rows_read(run.id.no, n.at, n.step, run.steps.T(n.step), std::move(tokens));
					s.making = true;
					out.jobs_changed++;
				}
				break;
			}
			case Kind::snapshot:	// a checkpoint of its storage: one read at a time, and none while one read is held (snapshot_needed)
				if (!makes_on_demand(n))
					keep = false;
				else if (std::none_of(run.snapshots.that_go().begin(), run.snapshots.that_go().end(), [&](const auto &kv) { return l.read_back(kv.first); }) &&
					 std::none_of(out.jobs.begin(), out.jobs.end(), [&](const auto &kv) { return kv.first.kind == Kind::snapshot && kv.second.making; })) {
					store.checkpoint_read(CheckpointId{ l.k, l.told.admission, n.at, n.step }, false);
					s.making = true;
					out.jobs_changed++;
				}
				break;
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

// A checkpoint read of its storage: for the run to take, or for who asked. The run sees to what is its own (the one it
// read to take is read no more; one that could not be read is no checkpoint); the bytes are a snapshot the run holds
// from here, last asked for when its job was (by no one: its own to take, and no one's time on it)
void RunExchange::checkpoint_read(const CheckpointId &c, bool ok, std::vector<char> &&data)
{
	Run &run = *lane.run;
	lane.checkpoint_read_done(c, ok);
	const Name n = snapshot_name(lane.told.request(), c.shard, c.step);
	const Values::Held *h = run.snapshots.held(n);
	const auto job = out.jobs.find(n);
	if (ok)
		out.made(run.snapshots, n, std::move(data), h ? h->used : job != out.jobs.end() ? job->second.used : 0);
	else
		out.not_made(run.snapshots, n, nullptr);
}

std::string RunExchange::waits(uint64_t now) const
{
	const Run &r = *lane.run;
	std::string s = std::format("; request {} (lane {}): cache {} attempt {}", r.id.request.str(), lane.k, r.work.kv.cache, r.work.attempt.number);
	if (!r.tokens.empty())
		s += std::format(", tokens of steps {} to {} ({})", r.tokens.begin()->first, r.tokens.rbegin()->first, r.tokens.size());
	if (r.work.kv.step)
		s += std::format(", step {} {}{}", r.work.kv.step->i, r.work.kv.step->running ? "running" : "waiting",
				 r.work.kv.step->waiting >= 0 ? std::format(" at all-reduce {}", r.work.kv.step->waiting) : "");
	return s + in.waits(now);
}

void RunExchange::piece_came(const Piece &p)
{
	if (p.name.kind == Kind::snapshot && p.name.at == lane.host.res.shard) {
		lane.run->snapshot_of = lane.host.res.shard;
		lane.run->snapshot_bytes = p.total;
	}
}

const std::vector<Want> &RunExchange::wants(const Sources &src, const std::vector<Peers::Changed> &heard, const std::vector<int32_t> &spoke, bool &same)
{
	for (const Name &n : std::exchange(lane.run->step_values_put, {}))
		src.expect_made_with(in, n);
	const Here &h = src.here;
	if (const AskedBy by{ lane.told, h.shard, h.role, peers.placed }; asked_by != by) {
		asked_by = by;
		asked_serial++;
	}
	Run &run = *lane.run;
	const Key k{ run.req.has_value(), h.shard, lane.host.res.loaded, h.role, lane.told, run.work.kv.cache, run.work.kv.step ? run.work.kv.step->i : NONE,
		     run.work.kv.step ? run.work.kv.step->waiting : -1, run.work.kv.too_late, out.jobs_changed, run.cps.changes(), peers.placed,
		     lane.host.res.stored_changes };
	const bool anew = !key || *key != k;
	key = k;
	const std::vector<Want> &ws = src.wants_kept(*this, wanted, anew, run.held_changed, std::exchange(in.noted, {}), heard);
	same = wanted.same;
	judge_again(src, heard, spoke, std::exchange(in.lacked, {}));
	const bool is = stuck(src);
	if (src.verify && is != stuck_anew(src)) {
		src.net.log(std::format("node {}: lane {}: what it kept of whether it is stuck is other than it is", src.id, lane.k));
		std::abort();
	}
	stuck_in = is ? std::optional<Attempt>(run.work.attempt) : std::nullopt;
	return ws;
}

// Of a group of what the run wants, what holds the run up: with no KV cache, the KV cache to take; while its next step
// is stopped for it, what that step begins with; the sum the step waits at, and a part of it. (Which needs there are,
// and whether one holds the run up so, is laid out anew when the KV cache, the step or its all-reduce is other: Key)
bool RunExchange::holds_up(const Need &g) const
{
	switch (g.of) {
	case Need::Of::kv_cache: return lane.run->work.kv.cache == NONE;
	case Need::Of::value:
	case Need::Of::round: return g.holds_up == HoldsUp::stopped;
	default: return false;
	}
}

// Whether what holds the run up by group g is gone: a want of it is (Sources::gone: every candidate believed answered
// since it was lacked that it holds it not and is not to make it); of the all-reduce, the sum and a part, so that it
// comes of no node and cannot be added here; or of it a slice of the sum that another shard's nodes add
// (Sources::want_slices). Kept with the group, of each want with the nodes it was judged by (Wanted::Routed::Judged):
// only the wants not as last judged are judged again
void RunExchange::judge(const Sources &src, Wanted::Routed &g) const
{
	g.judged = true;
	g.gone = false;
	g.of.resize(g.wants.size());
	const bool up = holds_up(g.need);
	const Reading rd = reading();
	const int32_t rank = lane.host.layout.rank(src.here.shard);
	bool sum = false, part = false, slice = false;
	for (size_t i = 0; i < g.wants.size(); i++) {
		const Name &n = g.wants[i].name;
		Wanted::Routed::Judged &j = g.of[i];
		if (!j.fresh) {
			j = Wanted::Routed::Judged{ true, false, Wanted::Routed::none };
			if (const auto a = in.asked.find(n); up && a != in.asked.end() && a->second.lacked_since != 0)
				j.gone = src.gone(g.wants[i], rd, a->second.lacked_stamp, &j.by);
		}
		(n.kind == Kind::sum ? sum : part) |= j.gone;
		slice = slice || (j.gone && n.kind == Kind::sum && n.slice >= 0 && n.slice != rank);
		g.gone = g.gone || j.gone;
	}
	if (g.need.of == Need::Of::round)
		g.gone = slice || (sum && part);
}

// What was judged of a want is judged anew: its ask began or is no more (lacked); a node it was judged by is heard, or
// what is heard of it turned (as it said, by time alone, or forgotten: heard)
void RunExchange::judge_again(const Sources &src, const std::vector<Peers::Changed> &heard, const std::vector<int32_t> &spoke, const std::vector<Name> &lacked)
{
	if (heard.empty() && spoke.empty() && lacked.empty())
		return;
	const Reading rd = reading();
	for (Wanted::Routed &g : wanted.needs) {
		if (!holds_up(g.need))	// (what it judges of each want stays: none of it is gone)
			continue;
		for (size_t i = 0; i < g.wants.size() && i < g.of.size(); i++) {
			Wanted::Routed::Judged &j = g.of[i];
			if (!j.fresh)
				continue;
			const auto by = [&](int32_t x) { return j.by == x || (j.by == Wanted::Routed::any && src.is_candidate(g.wants[i], rd, x)); };
			if (std::find(lacked.begin(), lacked.end(), g.wants[i].name) != lacked.end() || std::any_of(spoke.begin(), spoke.end(), by) ||
			    std::any_of(heard.begin(), heard.end(), [&](const Peers::Changed &h) { return by(h.x); })) {
				j.fresh = false;
				g.judged = false;
			}
		}
	}
}

bool RunExchange::stuck(const Sources &src)
{
	const Run &run = *lane.run;
	if (!src.here.on_shard() || run.work.attempt != lane.told.attempt)
		return false;
	if (!lane.goes_on())	// what its next step takes is kept no more, by the low watermark it is told: no one need be asked
		return true;
		case Need::Of::round: {	// the sum is gone, and of its parts one: it comes of no node and cannot be added here
			for (const Want &w : g.wants)
	for (Wanted::Routed &g : wanted.needs) {
		if (!g.judged)
			judge(src, g);
		if (g.gone)
			return true;
	}
	return false;
}

// ... judged as things are, nothing kept (Settings::verify)
bool RunExchange::stuck_anew(const Sources &src) const
{
	const Run &run = *lane.run;
	if (!src.here.on_shard() || run.work.attempt != lane.told.attempt)
		return false;
	if (!lane.goes_on())
		return true;
	return std::any_of(wanted.needs.begin(), wanted.needs.end(), [&](const Wanted::Routed &r) {
		Wanted::Routed g;
		g.need = r.need;
		g.wants = r.wants;
		judge(src, g);
		return g.gone;
	});
}

}	// namespace protocol
