// What others ask of a node: given if it holds it; else made or read of its storage for them; else answered with what
// it says of itself alone. The pieces it gives go to its link up (protocol/uplink.h).
#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/bytes.h"
#include "protocol/node.h"

namespace protocol {

// each ask: given, if it holds what is asked; else what it makes or reads for who asks is begun (make_for), and the ask
// is kept where asks are (keep_ask, node_subscribe.cpp); the asker is answered at once that it was heard (what it gives
// waits for its link up). What is of a request in no lane here it does not have, and will not
void Node::answer(const Datagram &d)
{
	for (const Ask &a : d.asks) {
		const Awaited wait{ a.off, a.len, now, d.echo.t };
		if (!a.name.request) {
			if (a.name.kind != Kind::weights)
				continue;
			const Values::Bytes range = weights_read.share(a.name);
			if (!range && a.ready)
				continue;
			if (range)
				weights_read.asked(a.name, now);
			else if (auto it = weights_out.jobs.find(a.name); it != weights_out.jobs.end())
				it->second.used = now;
			else if (res.stored.count(a.name.at)) {
				weights_out.jobs[a.name] = Job{ false, now, d.from };
				weights_out.used(now);
			}
			if (range)
				up.give(d.from, a, *range, d.echo.t, now, ev.link(d.from));
				up.give(d.from, a, range, d.echo.t, now, ev.link(d.from), precedence(d.from, nullptr));
				up.give(d.from, a, range, d.echo.t, now, peers.ev.link(d.from));
			else
				keep_ask(weights_out, nullptr, a.name, d.from, wait);
			continue;
		}
		Lane *of = nullptr;	// a lane its request is in: of two, one that holds it
		Values::Bytes b;
		for (Lane &l : lanes_)
			if (l.run && l.told.request() == a.name.request && !b) {
				of = &l;
				b = to_give(l, a.name);
			}
		if (!of || (!b && a.ready))	// (asked only if it holds it: nothing kept of the ask, nothing made for it)
			continue;
		if (!b && a.name.kind == Kind::snapshot && a.name.round == packed_round) {	// its KV cache as it is (node_catch_up.cpp)
			answer_kv_cache_ask(*of, d.from, a, wait);
			continue;
		}
		if (!b) {
			make_for(*of, a.name, d.from);
			keep_ask(of->run->out, of, a.name, d.from, wait);
			continue;
		}
		of->run->values.asked(a.name, now);
		up.give(d.from, a, *b, d.echo.t, now, ev.link(d.from));
		up.give(d.from, a, b, d.echo.t, now, ev.link(d.from), precedence(d.from, of));
		up.give(d.from, a, b, d.echo.t, now, peers.ev.link(d.from));
	}
	if (d.asking) {
		const int first = d.asks.empty() ? -1 : lane_of(d.asks.front().name.request);
		send(d.from, role_ ? tells(d.from, first) : head_to(d.from, first, datagram_bytes));
	}
}

// what it makes or reads for who asks: the head's part of its shard, a stage before the last; the tables' rows; a
// checkpoint its storage holds (written or not)
bool Node::makes_on_demand(const Lane &l, const Name &n) const
{
	const Run &run = *l.run;
	switch (n.kind) {
	case Kind::part: return n.round == head_round && n.at == res.shard && !layout.last_stage(res.shard) && run.req && n.step < run.steps.L();
	case Kind::rows: return run.req && layout.holds_tables(id, n.at) && n.step < run.steps.L();
	case Kind::snapshot:
		return n.round != packed_round && n.by == id && (stores(l, n.at, n.step) || cps.puts(CheckpointId{ l.k, l.told.admission, n.at, n.step }));
	default: return false;
	}
}

void Node::make_for(Lane &l, const Name &n, int32_t from)
{
	std::map<Name, Job> &jobs = l.run->out.jobs;
	if (auto it = jobs.find(n); it != jobs.end())
		it->second.used = now;
	else if (makes_on_demand(l, n)) {
		jobs[n] = Job{ false, now, from };
		l.run->out.jobs_changed++;
		l.run->out.used(now);
	}
}

// what waits for its link up leaves (Uplink::drain): but what is for a node taken as absent
void Node::drain()
{
	up.drain(
		now, tick_ns(), [&](int32_t to) { return peers.ev.absent(to, now); },
		[&](int32_t to, Piece &&piece) {
			Datagram d = head_to(to, lane_of(piece.name.request), header_most);
			d.piece = std::move(piece);
			return send(to, std::move(d));
		});
}

// ---- what it makes or reads for others

// what it was asked to make for others and can: made, or read of its storage; what it cannot make goes
void Node::serve_made(Lane &l)
{
	Run &run = *l.run;
	const RequestId &request = l.told.request();
	const auto read_for_others = [&](const Name &n) { return n.kind == Kind::snapshot && n.round != packed_round && n.by == id; };
	for (auto it = run.out.jobs.begin(); it != run.out.jobs.end();) {
		const Name &n = it->first;
		Job &s = it->second;
		bool keep = true;
		if (!s.making)
			switch (n.kind) {
			case Kind::part:	// the head's part of its shard, of the last stage's output
				if (n.round != head_round || n.at != res.shard || layout.last_stage(res.shard) || !run.req)
					keep = false;
				else if (run.work.heading == NONE && res.loaded == res.shard && res.loading < 0)
					if (const std::vector<char> *h = held(l, handed_name(request, graph.LAST(), n.step))) {
						const int32_t T = int_at(*h, 0);
						cmp.head(run.id, n.step, std::vector<char>(h->begin() + 4 + 4 * (long)T, h->end()));
						run.work.heading = n.step;
					}
				break;
			case Kind::rows: {
				std::vector<int32_t> tokens;
				if (!layout.holds_tables(id, n.at) || !run.req)
					keep = false;
				else if (rows_tokens(l, n.at, n.step, tokens, nullptr)) {
					store.rows_read(run.id.no, n.at, n.step, run.steps.T(n.step), std::move(tokens));
					s.making = true;
					run.out.jobs_changed++;
				}
				break;
			}
			case Kind::snapshot:	// a checkpoint of its storage: one read for others at a time (snapshot_needed)
				if (!makes_on_demand(l, n))
					keep = false;
				else if (std::none_of(run.values.that_go().begin(), run.values.that_go().end(), [&](const auto &kv) { return read_for_others(kv.first); }) &&
					 std::none_of(run.out.jobs.begin(), run.out.jobs.end(), [&](const auto &kv) { return read_for_others(kv.first) && kv.second.making; })) {
					store.checkpoint_read(CheckpointId{ l.k, l.told.admission, n.at, n.step }, false);
					s.making = true;
					run.out.jobs_changed++;
				}
				break;
			default: keep = false;
			}
		if (!keep)
			run.out.jobs_changed++;
		it = keep ? std::next(it) : run.out.jobs.erase(it);
	}
}

void Node::serve_weights()
{
	for (auto it = weights_out.jobs.begin(); it != weights_out.jobs.end();) {
		const Name &n = it->first;
		Job &s = it->second;
		bool keep = true;
		if (!s.making) {
			const uint64_t range = terms.range_bytes, off = (uint64_t)n.step * range, total = cmp.shard_bytes(n.at);
			keep = res.stored.count(n.at) && off < total;
			if (keep) {
				store.shard_read(n.at, n.step, off, (size_t)std::min(range, total - off));
				s.making = true;
			}
		}
		it = keep ? std::next(it) : weights_out.jobs.erase(it);
	}
}

// what it made for others, and what it was to, goes once no one asked for a timeout (a snapshot it holds whole:
// Node::snapshot_needed)
//
// Looked for when the earliest of them may have gone (Give::used_since), not each time
void Node::expire(Give &g, Values &v) const
{
	const auto job_goes = [&](const auto &kv) { return !kv.second.making && now - kv.second.used > peers.ev.timeout; };
	const auto value_goes = [&](const Name &n, const Values::Held &h) { return h.kept == Values::Kept::asked && n.kind != Kind::snapshot && now - h.used > peers.ev.timeout; };
	if (!Give::gone_by(g.used_since, now, peers.ev.timeout)) {
		if (verify && (std::any_of(g.jobs.begin(), g.jobs.end(), job_goes) ||
			       std::any_of(v.that_go().begin(), v.that_go().end(), [&](const auto &kv) { return value_goes(kv.first, kv.second); }))) {
			net.log(std::format("node {}: what it made for others was to be looked at", id));
			std::abort();
		}
		return;
	}
	if (std::erase_if(g.jobs, job_goes))
		g.jobs_changed++;
	v.drop(value_goes);
	g.used_since = Give::none;
	for (const auto &[n, job] : g.jobs)
		if (!job.making)
			g.used(job.used);
	for (const auto &[n, h] : v.that_go())
		if (h.kept == Values::Kept::asked && n.kind != Kind::snapshot)
			g.used(h.used);
}

// what it was to make or read for others is made: a value it holds, while it is asked for
void Node::made_for(Give &g, Values &v, const Name &n, std::vector<char> &&bytes, uint64_t used)
{
	if (g.jobs.erase(n))
		g.jobs_changed++;
	v.put(n, std::move(bytes), Values::Kept::asked, used);
	g.used(used);
}

// ... or was not: it is read no more
void Node::not_made_for(Give &g, Values &v, const Name &n, const uint64_t *used)
{
	if (v.held(n)) {
		if (used)
			v.asked(n, *used);
		return;
	}
	Job &job = g.jobs[n];
	g.jobs_changed++;
	job.making = false;
	if (used)
		job.used = *used;
	g.used(job.used);
}

// The head's part its compute side made: of the shard whose weights made it, the one loaded in this load epoch
// (lane_of), whatever shard the node is on by now (sent on to one it has yet to load, it is on that one already)
void Node::head_made(const Ticket &of, std::vector<char> &&argmax)
{
	Lane *l = lane_of(of, Of::run);
	if (!l || res.loaded < 0)
		return;
	const int32_t step = of.step;
	if (l->run->work.heading == step)
		l->run->work.heading = NONE;
	made_for(l->run->out, l->run->values, part_name(l->told.request(), res.loaded, head_round, step), std::move(argmax), now);
	settle();
}

void Node::checkpoint_read_done(const CheckpointId &c, bool ok, std::vector<char> &&data)
{
	Lane *l = lane_of(c);
	if (!l)
		return;
	if (c.shard == res.shard && l->run->work.kv.reading == c.step)
		l->run->work.kv.reading = NONE;
	// (asked for by no one: its own to take, and no one's time on it)
	const Name n = snapshot_name(l->told.request(), c.shard, c.step, id);
	Give &g = l->run->out;
	const Values::Held *h = l->run->values.held(n);
	const auto job = g.jobs.find(n);
	if (ok)
		made_for(g, l->run->values, n, std::move(data), h ? h->used : job != g.jobs.end() ? job->second.used : 0);
	else {
		cps.unreadable(c);
		not_made_for(g, l->run->values, n, nullptr);
	}
	settle();
}

void Node::shard_read_done(int q, int r, bool ok, std::vector<char> &&data)
{
	if (ok)
		made_for(weights_out, weights_read, weights_name(q, r), std::move(data), now);
	else
		not_made_for(weights_out, weights_read, weights_name(q, r), &now);
	settle();
}

void Node::rows_read_done(uint32_t run_no, int g, int32_t step, bool ok, std::vector<char> &&data)
{
	Lane *l = lane_of_run(run_no);
	if (!l)
		return;
	if (ok)
		made_for(l->run->out, l->run->values, rows_name(l->told.request(), g, step), std::move(data), now);
	else
		not_made_for(l->run->out, l->run->values, rows_name(l->told.request(), g, step), &now);
	settle();
}

}	// namespace protocol
