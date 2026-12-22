// What others ask of a node: given if it holds it, else made or read of its storage for them, or waited for; the pieces it
// gives, behind one another on its link up.
#include <algorithm>

#include "protocol/bytes.h"
#include "protocol/node.h"

namespace protocol {

// each ask: given, or answered once it has it; the asker is answered at once that it was heard (what it gives waits for
// its link up). What is of a request in no lane here it does not have, and will not
void Node::answer(const Datagram &d)
{
	for (const Ask &a : d.asks) {
		const Awaited wait{ a.off, a.len, now, d.echo.t };
		if (!a.name.request) {
			if (a.name.kind != Kind::weights)
				continue;
			const std::vector<char> *range = weights_read.get(a.name);
			if (range)
				weights_read.asked(a.name, now);
			else if (auto it = weights_out.jobs.find(a.name); it != weights_out.jobs.end())
				it->second.used = now;
			else if (stored_shards.count(a.name.at))
				weights_out.jobs[a.name] = Job{ false, now, d.from };
			if (range)
				up.give(d.from, a, *range, d.echo.t, now, ev.link(d.from));
			else
				weights_out.awaited[a.name][d.from] = wait;
				keep_ask(weights_out, nullptr, a.name, d.from, wait);
			continue;
		}
		Lane *of = nullptr;	// a lane its request is in: of two, one that holds it
		const std::vector<char> *b = nullptr;
		std::optional<std::vector<char>> cut;
		for (Lane &l : lanes_)
			if (l.run && l.told.request() == a.name.request && !b) {
				of = &l;
				b = held(l, a.name);
				if (!b && (cut = slice_held(l, a.name)))
					b = &*cut;
			}
		if (!of)
			continue;
		if (!b) {
			make_for(*of, a.name, d.from);
			of->run->out.awaited[a.name][d.from] = wait;
			make_for(*of, a.name, d.from);
			keep_ask(of->run->out, of, a.name, d.from, wait);
			continue;
		}
		of->run->values.asked(a.name, now);
		up.give(d.from, a, *b, d.echo.t, now, ev.link(d.from));
	}
	if (d.asking)
		send(d.from, head_to(d.from, d.asks.empty() ? -1 : lane_of(d.asks.front().name.request), datagram_bytes));
}

void Node::make_for(Lane &l, const Name &n, int32_t from)
{
	const Run &run = *l.run;
	std::map<Name, Served> &served = l.run->out.served;
	if (auto it = served.find(n); it != served.end()) {
		it->second.used = now;
		return;
	}
	bool can = false;
	switch (n.kind) {
	case Kind::part:
		can = n.round == head_round && n.at == shard_ && !layout.last_stage(shard_) && run.req && n.step < run.steps.L();
		break;
	case Kind::rows: can = run.req && layout.holds_tables(id, n.at) && n.step < run.steps.L(); break;
	case Kind::snapshot: can = n.by == id && stores(l, n.at, n.step); break;
	default: break;
	}
	if (can)
	std::map<Name, Job> &jobs = l.run->out.jobs;
	if (auto it = jobs.find(n); it != jobs.end())
		jobs[n] = Job{ false, now, from };
}

// the asks it kept: each answered once it holds what was asked, or dropped a timeout after it came
void Node::give_awaited(Give &g, const Lane *l)
{
	for (auto it = g.awaited.begin(); it != g.awaited.end();) {
		const std::vector<char> *b = nullptr;
		std::optional<std::vector<char>> cut;
		if (l) {
			b = held(*l, it->first);
			if (!b && (cut = slice_held(*l, it->first)))
				b = &*cut;
		} else if (auto s = g.served.find(it->first); s != g.served.end() && s->second.made)
			b = &s->second.bytes;
		for (auto a = it->second.begin(); a != it->second.end();)
			if (b) {
				give(a->first, Ask{ it->first, a->second.off, a->second.len }, *b, a->second.echo);
				up.give(a->first, Ask{ *as, a->second.off, a->second.len }, *b, a->second.echo, now);
				a = it->second.erase(a);
			} else if (now - a->second.at > ev.timeout)
				a = it->second.erase(a);
			else
				++a;
		it = it->second.empty() ? g.awaited.erase(it) : std::next(it);
	}
}

			outbox.push_back(Queued{ to, piece_at(a.name, bytes, off) });
// what waits for its link up leaves (Uplink::drain): but what is for a node taken as absent
void Node::drain()
{
	while (!outbox.empty() && link_free < now + tick_ns()) {
		Queued q = std::move(outbox.front());
		outbox.pop_front();
			outbox.push_back(Queued{ q.to, q.piece, true });
	up.drain(
		now, tick_ns(), [&](int32_t to) { return ev.absent(to, now); },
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
				if (n.round != head_round || n.at != shard_ || layout.last_stage(shard_) || !run.req)
					keep = false;
				else if (run.work.heading == NONE && loaded_ == shard_ && loading < 0)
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
				}
				break;
			}
			case Kind::snapshot:
				if (n.by != id || !stores(l, n.at, n.step))
					keep = false;
				else {
				else if (std::none_of(run.values.all().begin(), run.values.all().end(), [&](const auto &kv) { return read_for_others(kv.first); }) &&
					 std::none_of(run.out.jobs.begin(), run.out.jobs.end(), [&](const auto &kv) { return read_for_others(kv.first) && kv.second.making; })) {
					store.checkpoint_read(CheckpointId{ l.k, l.told.admission, n.at, n.step }, false);
					s.making = true;
				}
				break;
			default: keep = false;
			}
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
			keep = stored_shards.count(n.at) && off < total;
			if (keep) {
				store.shard_read(n.at, n.step, off, (size_t)std::min(range, total - off));
				s.making = true;
			}
		}
		it = keep ? std::next(it) : weights_out.jobs.erase(it);
	}
}

// what it made for others goes once no one asked for a timeout
// what it made for others, and what it was to, goes once no one asked for a timeout (a snapshot it holds whole:
// Node::snapshot_needed)
void Node::expire(Give &g, Values &v) const
{
	std::erase_if(g.served, [&](const auto &kv) { return !kv.second.making && now - kv.second.used > ev.timeout; });
	std::erase_if(g.jobs, [&](const auto &kv) { return !kv.second.making && now - kv.second.used > ev.timeout; });
	v.drop([&](const Name &n, const Values::Held &h) { return h.kept == Values::Kept::asked && n.kind != Kind::snapshot && now - h.used > ev.timeout; });
}

// what it was to make or read for others is made: a value it holds, while it is asked for
void Node::made_for(Give &g, Values &v, const Name &n, std::vector<char> &&bytes, uint64_t used)
{
	g.jobs.erase(n);
	v.put(n, std::move(bytes), Values::Kept::asked, used);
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
	job.making = false;
	if (used)
		job.used = *used;
}

void Node::head_made(uint64_t t, uint32_t epoch, uint32_t run_no, int32_t step, std::vector<char> &&argmax)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l)
		return;
	if (l->run->work.heading == step)
		l->run->work.heading = NONE;
	made_for(l->run->out, l->run->values, part_name(l->told.request(), shard_, head_round, step), std::move(argmax), now);
	settle();
}

void Node::checkpoint_read_done(uint64_t t, const CheckpointId &c, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	Lane *l = lane_of(c);
	if (!l)
		return;
	if (c.shard == shard_ && l->run->work.reading == c.step)
		l->run->work.reading = NONE;
	Served &s = l->run->out.served[snapshot_name(l->told.request(), c.shard, c.step, id)];
	s.used = now;
	// (asked for by no one: its own to take, and no one's time on it)
	const Name n = snapshot_name(l->told.request(), c.shard, c.step, id);
	Give &g = l->run->out;
	const Values::Held *h = l->run->values.held(n);
	const auto job = g.jobs.find(n);
	if (ok)
		made_for(g, l->run->values, n, std::move(data), h ? h->used : job != g.jobs.end() ? job->second.used : 0);
	else {
		checkpoints.erase(c);
		not_made_for(g, l->run->values, n, nullptr);
	}
	settle();
}

void Node::shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	if (ok)
		made_for(weights_out, weights_read, weights_name(q, r), std::move(data), now);
	else
		not_made_for(weights_out, weights_read, weights_name(q, r), &now);
	settle();
}

void Node::rows_read_done(uint64_t t, uint32_t run_no, int g, int32_t step, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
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
