// A node's process: its loop (what comes in is joined, replaced or put; then what it can do now, one action at a time),
// what it hears and says, what moves it (its shard, the coordinator's role) as every lane lets it, and where a
// request's run in a lane begins and ends.
#include <algorithm>
#include <format>

#include "protocol/node.h"

namespace protocol {

Node::Node(const Layout &l, const ModelShape &m, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st)
	: layout(l), terms(terms_of(s, m)), switches(switches_of(s)), times(timing_of(s)), group(group_identity(l, terms, times)), verify(s.verify != 0), id(id), net(n), cmp(c), store(st), graph(l, terms),
	  peers(id, l, terms, times, graph), up(times, terms.link, switches.parity), res(l, terms, id), lanes_((size_t)terms.lanes)
{
	for (int k = 0; k < peers.ev.lanes; k++) {
		lanes_[(size_t)k].k = k;
		lanes_[(size_t)k].terms = terms.request;
	}
}

void Node::start(uint64_t t, Life life, const std::set<int> &stored, const std::set<int> &tables, const std::vector<StoredCheckpoint> &checkpointed)
{
	now = peers.born = t;
	peers.ev.life = life;
	res.stored = std::set<int32_t>(stored.begin(), stored.end());
	res.tables = std::set<int32_t>(tables.begin(), tables.end());
	checkpoints_found.found(checkpointed, lanes(), store);
	res.shard = layout.home(id);
	period_at = t;
	settle();
}

// ---- what comes in

void Node::input(uint64_t t, Arrived &&in)
{
	now = std::max(now, t);
	message(in.from, std::move(in.bytes));
}

void Node::input(uint64_t t, const Due &in)
{
	now = std::max(now, t);
	if (in.of == Due::Of::link)
		drain();
	else
		tick();
}

void Node::input(uint64_t t, Computed &&in)
{
	now = std::max(now, t);
	switch (in.what) {
	case Computed::What::partial: partial_out(in.of, in.allreduce, std::move(in.bytes)); break;
	case Computed::What::sum: sum_out(in.of, in.allreduce, std::move(in.bytes)); break;
	case Computed::What::hidden: hidden_out(in.of, std::move(in.bytes)); break;
	case Computed::What::done: done(in.of, std::move(in.result)); break;
	case Computed::What::head: head_made(in.of, std::move(in.bytes)); break;
	case Computed::What::kv_cache_lost: kv_cache_lost(in.of); break;
	case Computed::What::snapshot: snapshot_ready(in.of, std::move(in.bytes)); break;
	case Computed::What::loaded: loaded(in.of.load_epoch, in.ok); break;
	}
}

void Node::input(uint64_t t, Stored &&in)
{
	now = std::max(now, t);
	switch (in.what) {
	case Stored::What::checkpoint_read: checkpoint_read_done(in.checkpoint, in.ok, std::move(in.data)); break;
	case Stored::What::checkpoint_written: checkpoint_written(in.checkpoint); break;
	case Stored::What::range_read: range_read_done(in.range, in.ok, std::move(in.data)); break;
	case Stored::What::range_written: range_written(in.range); break;
	case Stored::What::rows_read: rows_read_done(in.run, in.stage, in.step, in.ok, std::move(in.data)); break;
	}
}

void Node::message(int from, std::vector<char> &&bytes)
{
	// a piece of a snapshot or of a shard's weights, alone in its datagram: it tells nothing of its sender, and the node
	// settles for it only as take says
	if (Piece p; decode_bulk(bytes, group, p)) {
		if (!layout.is_node(from) || from == id || !graph.of_layout(p.name))
			return;
		counts_.datagrams_in++;
		if (take(p, from))
			settle();
		return;
	}
	Datagram d;
	if (!decode(bytes, group, d))
		return;
	// a name that is none of the layout's values no node of the group says: the datagram is not one of its
	if (std::any_of(d.asks.begin(), d.asks.end(), [&](const Ask &a) { return !graph.of_layout(a.name); }) || (d.piece && !graph.of_layout(d.piece->name)))
		return;
	d.from = from;
	counts_.datagrams_in++;
	// an echo of another process's stamp, of its incarnation or a later one: its storage was wiped (it gave the incarnation
	// again), and the others heard a process before it; it takes the incarnation after, which its storage keeps for its
	// next start
	if (d.echo.t != 0 && d.echo.life != peers.ev.life && d.echo.life.incarnation >= peers.ev.life.incarnation) {
		peers.ev.life.incarnation = d.echo.life.incarnation + 1;
		store.incarnation_put(peers.ev.life.incarnation);
	}
	peers.ev.own_echo(d);
	hear(std::move(d));
	settle();
}

void Node::tick()
{
	// a poll period's work: what walks the nodes heard, the coordinator's decisions among it (a node's work for a datagram
	// or a tick is the same at any number of nodes)
	if (now - period_at >= times.poll) {
		period_at = now;
		up.forget(now, peers.ev.timeout);
		peers.heard_by_others = peers.others_hear(now);
		peers.listened = peers.listened || now - peers.born > peers.ev.timeout;
		forget_requesters();
		for (Lane &l : lanes_)
			if (l.run)
				pace(l);
		if (role_)
			decide();
		else
			probe();
	}
	if (role_)
		coordinate();
	settle();
	// who was asked and did not answer: again. After what it lacks was asked for (settle): of them, the one a value is
	// asked of was asked with it
	peers.ev.repeat_unanswered_asks(now, [&](int32_t x) { ask_about_itself(x); });
}

// ---- what it hears

void Node::hear(Datagram &&d)
{
	const bool node = layout.is_node(d.from);
	if (d.from == id || (!node && !layout.is_requester(d.from)))
		return;
	for (const Section &s : d.sections)
		if (!node)
			hear_requester(s);
		else if (s.lane < lanes_.size())
			hear_told(lanes_[s.lane], s.told);
	// a requester more than it keeps what they said of: it is heard again once another is forgotten
		const bool cut_off = node && ev.refutes_absence(d, now);
	const auto first = peers.ev.seen.lower_bound(layout.N);
	if (node || peers.ev.seen.count(d.from) || std::distance(first, peers.ev.seen.end()) < terms.requesters_heard) {
		const std::optional<uint64_t> cut_off = node ? peers.ev.refutes_absence(d, now) : std::nullopt;	// the network not cut until then
		// what it is believed to say of each lane, before and after: of a lane alone that is other, the steps it matters to
		const auto believed = [&](const Lane &l) -> std::optional<LaneRecord> {
			const LaneRecord *r = node ? fresh_record(d.from, l) : nullptr;
			if (!r)
				return std::nullopt;
			LaneRecord b;	// (what Graph::steps_other reads of it)
			b.attempt = r->attempt, b.cache = r->cache, b.since = r->since, b.step = r->step, b.round = r->round, b.handed = r->handed;
			b.made = r->made;
			return b;
		};
		std::vector<std::optional<LaneRecord>> before;
		for (const Lane &l : lanes_)
			before.push_back(believed(l));
		const Change c = peers.ev.heard(d, now);
		if (node && (c.self || c.answers || c.life || (c.lanes && lanes_.size() > 64)))
			peers.changed.push_back(Peers::Changed{ d.from });
		else if (node && c.lanes)
			for (const Lane &l : lanes_)
				if (c.lanes >> l.k & 1) {
					const std::optional<LaneRecord> after = believed(l);
					const std::optional<LaneRecord> &was = before[(size_t)l.k];
					peers.changed.push_back(Peers::Changed{ d.from, l.k, was && after ? graph.steps_other(*was, *after, l.told, l.terms.retention_steps) : Steps::all() });
				}
		if (c && node) {
			peers.on_shard(d.from, d.self.shard, d.self.role);
			note_made(d.from);
		}
		// one taken as absent answers, its process the same: the network was cut, and those judged absent meanwhile may
		// be there too. Each is as one never asked: the coordinator asks it at once, and what it decides waits for its
		// answer, or a timeout again (Evidence::settled)
		if (cut_off)
			for (int32_t x : ev.forget_absences(now)) {
			for (int32_t x : peers.ev.forget_absences(now, *cut_off)) {
				peers.changed.push_back(Peers::Changed{ x });
				if (role_)
					role_->poll_now.insert(x);
			}
		if (node && d.stamp == peers.ev.seen.at(d.from).theirs) {	// the latest it said
			if (d.self.role) {
				peers.coordinators[d.from] = d.wish;
				for (const Guest &g : d.guests)
					peers.on_shard(g.node, g.shard, false);
				for (const Guest &g : d.holders)
					peers.holds_on(g.node, g.shard);
			} else
				peers.coordinators.erase(d.from);
		}
		// a requester that heard of no coordinator takes it as the one
		peers.listened = peers.listened || (!node && d.self.coordinator == id);
	}
	if (d.piece)
		take(*d.piece, d.from);
	if (d.asking || !d.asks.empty())
		answer(d);
}

// what it has and whether it has all, wherever its request is; and what it heard of the lane it is in
void Node::hear_requester(const Section &s)
{
	if (s.told.admission.epoch != 0 && s.lane < lanes_.size())
		hear_told(lanes_[s.lane], s.told);
	for (Lane &l : lanes_)
		if (l.told.live() && l.told.request() == s.told.request()) {
			Told t = l.told;
			t.done = s.told.done;
			t.collected = s.told.collected;
			tell(l, t);
		}
}

// What another says a lane is told, joined. A coordinator told what a coordinator decides, and it did not decide it:
// another holds the role too, or held it since, and decided it by nodes this one may take as absent (a cut healed, and
// what is told came across it before they were heard). Each of them is as one never asked: it asks it at once, and what
// it decides waits for its answer, or a timeout again (Evidence::settled)
void Node::hear_told(Lane &l, const Told &t)
{
	const Told before = l.told;
	tell(l, t);
	const Told &told = l.told;
	if (role_ && (told.admission != before.admission || told.completed != before.completed || told.completing != before.completing ||
		      told.attempt != before.attempt || told.watermark != before.watermark))
		for (int32_t x : peers.ev.forget_absences(now)) {
			peers.changed.push_back(Peers::Changed{ x });
			role_->poll_now.insert(x);
		}
}

// what node x says, lane by lane, that it made with KV caches it let go of and holds: the shards it is asked for their
// values of from here on, with the nodes on them (Graph::holders); those and no other, by what it says itself (this
// node: by its own records, which the coordinator tells the others of as it does of any node's)
void Node::note_made(int32_t x)
{
	if (!layout.is_node(x))
		return;
	std::vector<int32_t> shards;
	for (const Lane &l : lanes_)
		if (const LaneRecord *r = x == id ? &l.rec : fresh_record(x, l))
			for (const Made &m : r->made)
				shards.push_back(m.shard);
	peers.holds_of(x, shards);
}

// a requester not heard for a timeout is forgotten, but one whose request is in a lane: whether it is there decides whether
// the lane is free (admit)
void Node::forget_requesters()
{
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end();) {
		const int32_t x = it->first;
		ev.judge_from(x, now);
		const bool in_lane = std::any_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) { return l.told.live() && l.told.request().requester == x; });
		it = ev.absent(x, now) && !in_lane ? ev.seen.erase(it) : std::next(it);
	}
	peers.ev.forget_absent_requesters(now, [&](int32_t x) {
}

// at each poll period: a node of its shard; a coordinator it has not heard of lately (to be heard again or found absent;
// one taken as absent, once a timeout); with no coordinator believed, the nodes before it in the order, whatever they
// said before: whether one of them can take the role decides whether it may
void Node::probe()
{
	std::vector<int32_t> on;
	if (res.shard >= 0)
		for (int32_t x : graph.nodes_on(res.shard))
			if (x != id)
				on.push_back(x);
	if (!on.empty())
		ask_about_itself(on[peers.probe_turn++ % on.size()]);
	for (const auto &[x, w] : peers.coordinators)
		if (x != id && !peers.ev.fresh(x, now) && peers.ev.ask_due(x, now))
			ask_about_itself(x);
	if (peers.coordinator(now) < 0)
		for (int32_t x : peers.preds())
			ask_about_itself(x);
}

void Node::ask_about_itself(int32_t x)
{
	if (x == id || (!layout.is_node(x) && !peers.ev.heard_of(x)))	// (a requester's address comes with what it sends)
		return;
	if (role_) {
		poll(x);
		return;
	}
	Datagram d = head_to(x, -1, datagram_bytes);
	d.asking = true;
	send(x, std::move(d));
}

// ---- what it says

Self Node::make_self() const
{
	Self s;
	s.shard = res.shard;
	s.loaded = shard_loaded();
	s.role = role();
	s.spare = spare();
	s.storage = res.said();
	s.coordinator = role_ ? id : peers.coordinator(now);
	if (s.coordinator >= 0 && s.coordinator != id) {
		const Entry *e = peers.ev.fresh_entry(s.coordinator, now);
		s.coordinator_age = e ? now - e->echo : peers.ev.timeout;
	}
	return s;
}

Datagram Node::head_to(int32_t to, int first, size_t most)
{
	Datagram d;
	d.from = id;
	d.echo = peers.ev.echo_for(to);
	d.self = self_;
	if (role_)
		if (auto w = role_->wishes.find(to); w != role_->wishes.end())
			d.wish = w->second;
	size_t size = header_size(d);
	auto add = [&](const Lane &l) {
		Section s{ (uint8_t)l.k, l.told, l.rec };
		if (!d.sections.empty() && size + section_size(s) > most)
			return false;
		size += section_size(s);
		d.sections.push_back(std::move(s));
		return true;
	};
	if (first >= 0)
		add(lanes_[(size_t)first]);
	const uint32_t C = (uint32_t)lanes_.size(), turn = lane_turn++;
	for (uint32_t i = 0; i < C; i++)
		if (const uint32_t k = (turn + i) % C; (int)k != first && !add(lanes_[k]))
			break;
	return d;
}

uint64_t Node::send(int32_t to, Datagram &&d)
{
	stamped = std::max(now, stamped + 1);
	d.stamp = Stamp{ peers.ev.life, stamped };
	if (d.asking)
		peers.ev.asking(to, stamped);
	std::vector<char> b = encode(d, group);
	counts_.datagrams_out++;
	counts_.bytes_out += b.size();
	up.sent(b.size(), now);
	net.send(to, std::move(b));
	return stamped;
}

// ---- what it does now

void Node::settle()
{
	while (next()) {
	}
	for (Lane &l : lanes_)
		if (l.run) {
			// (the compute side answers by an input of its own: no stop goes by between two settlings unseen)
			KvCache &kv = l.run->work.kv;
			if (kv.step && kv.step->running)
				kv.stopped_at = 0;
			else if (kv.stopped_at == 0)
				kv.stopped_at = now;
			store_snapshots(l);
		}
	retain();
	for (Lane &l : lanes_)
		if (l.run)
			serve_made(l);
	serve_weights();
	self_ = make_self();
	for (Lane &l : lanes_)
		l.rec = make_record(l);
	note_made(id);
	if (role_) {			// what it just decided, told at once
		const std::set<int32_t> now_ = std::move(role_->poll_now);
		role_->poll_now.clear();
		for (int32_t x : now_)
			poll(x);
	}
	for (Lane &l : lanes_)
		if (l.run) {
			l.run->held_changed = l.run->values.changed();
			for (const Name &n : l.run->snapshots.changed())
				l.run->held_changed.push_back(n);
			give_awaited(l.run->out, l.run->held_changed, &l);
		}
	give_awaited(weights_out, weights_read.changed(), nullptr);
	ask();
	drain();
}

bool Node::next()
{
	for (Lane &l : lanes_)					// Follow: a coordinator's too, of the KV cache it keeps
		if (l.run && follow(l))
			return true;
	if (role_) {
		const int32_t c = peers.coordinator(now);		// StepDown: a coordinator before it in the order is heard
		if (c >= 0 && order_of(c, layout.N) < order_of(id, layout.N)) {
			net.log(std::format("node {}: steps down for {}", id, c));
			role_.reset();
			return true;
		}
		if (keeps_kv_cache() && leave_ok()) {		// LeaveKept
			drop_kv_caches();
			return true;
		}
		return admit();
	}
	if (take_over_ok()) {					// TakeOver
		net.log(std::format("node {}: takes the coordinator's role over", id));
		role_.emplace(id, self_, layout, terms, peers.ev, graph, net, now);
		counts_.take_overs++;
		return true;
	}
	if (const int32_t w = wished(); w != res.shard && leave_ok()) {	// Assign
		net.log(std::format("node {}: assigned shard {} (was {})", id, w, res.shard));
		drop_kv_caches();
		res.shard = w;
		counts_.moves++;
		return true;
	}
	if (res.loaded != res.shard)
		return load();
	if (res.pull())		// the tables its storage is to hold and does not
		return true;
	for (Lane &l : lanes_)
		if (l.run && l.run->req && next_in(l))
			return true;
	return false;
}

// A lane is told of: what is of an admission before, or of a request done, goes whole (its run); a request in it has a run.
// The one place where a run begins and ends
void Node::tell(Lane &l, const Told &t)
{
	const Admission before = l.told.admission;
	l.told.join(t);
	if (l.told.admission == before && l.run.has_value() == l.told.live())
		return;
	if (l.run) {
		cmp.run_over(l.run->id.no);
		l.run->cps.drop(store);
	}
	l.run.reset();
	l.rec = LaneRecord{};
	if (l.told.live()) {
		l.terms = terms.request;
		const RunId run{ ++run_counter, run_turn(l.told.admission.epoch, l.k), l.told.request() };
		l.run.emplace(run, l.k, l.told.admission, l.told.attempt, ++version_counter);
	}
	checkpoints_found.told(l.k, l.told, l.run ? &l.run->cps : nullptr, store);
}

void Node::drop_kv_caches()
{
	for (Lane &l : lanes_)
		if (l.run)
			drop_kv_cache(l);
}

bool Node::keeps_kv_cache() const
{
	return std::any_of(lanes_.begin(), lanes_.end(), [](const Lane &l) { return l.run && l.run->work.kv.cache != NONE; });
}

// Retains, of every lane; and of its run's checkpoints in the storage: the completed one and later ones and the
// attempt's start. (Those of an admission over go with their run, and those found of one as the process started as the
// lane is told: tell)
void Node::retain()
{
	for (Lane &l : lanes_)
		if (l.run) {
			retain(l);
			expire(l.run->out, l.run->values);
			l.run->cps.keep(l.told.completed, l.told.attempt.start, store);
		}
	expire(weights_out, weights_read);
}

// ---- its shard's weights

bool Node::load()
{
	if (res.to_load()) {
		drop_kv_caches();
		res.load(cmp);
		return true;
	}
	return res.pull();
}

void Node::loaded(uint32_t epoch, bool ok)
{
	if (!res.answered(epoch, ok))
		return;
	if (ok)
		net.log(std::format("node {}: ready on shard {}", id, res.loaded));
	settle();
}

void Node::range_written(const Name &range)
{
	res.written(range, store);
	settle();
}

// ---- what moves it

// node x of its shard, by its record r of a lane, ranks before it there: a farther KV cache, then a lower id
bool Node::ranks_before(int32_t x, const LaneRecord &r, const Lane &l) const
{
	return r.cache > l.run->work.kv.cache || (r.cache == l.run->work.kv.cache && x < id);
}

// Spare: it can be spared. It is on no shard; or every lane's request lets it: its shard keeps a node that ranks
// before it there for good, so that the guard (leave_ok) lets it go, at once or a step after it stops. Of the nodes that
// go on, each but the one of the lowest id, while a lower one keeps up, in its attempt and a step behind it at most
// (one not yet told of the request at its start): that does not turn with each step, as which node is farther on does,
// so the nodes after it in the order and the requester judge it as it does. A node that does not go on (left behind,
// past the retention) computes no more: the rank stands, and any node that ranks before it spares it. With no request,
// its shard keeps a node of a lower id. Taking the role over, it keeps its KV caches until it may leave
bool Node::spare() const
{
	if (res.shard < 0)
		return true;
	const std::vector<int32_t> on = peers.mates(res.shard, now);
	if (std::none_of(lanes_.begin(), lanes_.end(), [](const Lane &l) { return l.run.has_value(); }))
		return std::any_of(on.begin(), on.end(), [&](int32_t x) { return x < id; });
	return std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) {
		if (!l.run)
			return true;
		const Work &w = l.run->work;
		const int K = l.terms.retention_steps;
		const bool on_going = graph.goes_on(res.shard, w.attempt, w.kv.cache, l.told, K);
		return std::any_of(on.begin(), on.end(), [&](int32_t x) {
			const LaneRecord *r = fresh_record(x, l);
			if (!r)
				return false;
			if (!on_going)
				return ranks_before(x, *r, l);
			return x < id && graph.goes_on(res.shard, r->attempt, r->cache, l.told, K) && r->attempt == w.attempt && r->cache >= w.kv.cache - 1;
		});
	});
}

// LeaveOK, of every lane: it holds no KV cache of it, or a node of its shard ranks before it in it
bool Node::leave_ok() const
{
	if (!keeps_kv_cache())
		return true;
	const std::vector<int32_t> on = peers.mates(res.shard, now);
	return std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) {
		return !l.run || l.run->work.kv.cache == NONE || std::any_of(on.begin(), on.end(), [&](int32_t x) {
			const LaneRecord *r = fresh_record(x, l);
			return r && ranks_before(x, *r, l);
		});
	});
}

// TakeOver: no coordinator believed (none heard, or each taken as absent), by it or by any node it hears (others_hear,
// as it found it at the last poll period), and it has listened; it can be spared; each of the nodes just before it in the
// order heard or absent, and unable to take the role itself. Whatever the requests: a coordinator is there between them
// too
bool Node::take_over_ok() const
{
	if (role_ || !peers.listened || peers.heard_by_others || peers.coordinator(now) >= 0 || !spare())
		return false;
	for (int32_t x : peers.preds()) {
		if (peers.ev.absent(x, now))
			continue;
		const Entry *e = peers.ev.fresh_entry(x, now);
		if (!e || (!e->self.role && e->self.spare))
			return false;
	}
	return true;
}

int32_t Node::wished() const
{
	const int32_t w = role_ ? -1 : peers.wish(now);
	return w >= 0 && w < layout.S ? w : res.shard;
}

const LaneRecord *Node::fresh_record(int32_t x, const Lane &l) const
{
	const Heard *h = peers.ev.fresh_said(x, l.k, now);
	return !h ? nullptr : h->told.admission == l.told.admission ? &h->rec : &at_start;
}

// ---- its lanes

Node::Lane *Node::lane_of_run(uint32_t run_no)
{
	for (Lane &l : lanes_)
		if (l.run && l.run->id.no == run_no)
			return &l;
	return nullptr;
}

Node::Lane *Node::lane_of(const Ticket &t, Of of)
{
	Lane *l = t.load_epoch == res.epoch ? lane_of_run(t.run) : nullptr;
	if (!l || of == Of::run)
		return l;
	const KvCache &kv = l->run->work.kv;
	if (t.kv_cache != kv.version || (of == Of::step && (!kv.step || kv.step->i != t.step)))
		return nullptr;
	return l;
}

Node::Lane *Node::lane_of(const CheckpointId &c)
{
	Lane *l = c.lane >= 0 && c.lane < lanes() ? &lanes_[(size_t)c.lane] : nullptr;
	return l && l->run && l->told.admission == c.admission ? l : nullptr;
}

int Node::lane_of(const RequestId &r) const
{
	for (const Lane &l : lanes_)
		if (l.run && l.told.request() == r)
			return l.k;
	return -1;
}

// ---- what is read of it

uint64_t Node::held_bytes() const
{
	uint64_t b = weights_in.held_bytes() + weights_read.bytes();
	if (role_ && role_->intake)
		b += role_->intake->fetch.held_bytes() + role_->intake->values.bytes();
	for (const Lane &l : lanes_)
		if (l.run)
			b += l.run->values.bytes() + l.run->snapshots.bytes() + l.run->in.held_bytes();
	return b;
}

std::string Node::waits() const
{
	std::string s = std::format("node {}: shard {}{}", id, res.shard, res.loaded == res.shard ? "" : " (not loaded)");
	if (role_)
		s += " (the coordinator)";
	auto fetching = [&](const Fetch &f) {
		for (const auto &[n, a] : f.asked)
			s += std::format("; asks {} of {} (for {:.3f} s{})", n.str(), a.to, (double)(now - a.lacked_since) / 1e9, a.len ? std::format(", window {}+{}", a.off, a.len) : "");
		for (const auto &[n, c] : f.coming)
			if (c.missing)
				s += std::format("; {} {} of {} pieces missing", n.str(), c.missing, c.have.size());
	};
	fetching(weights_in);
	if (role_ && role_->intake) {
		s += std::format("; takes request {} in", role_->intake->request.str());
		fetching(role_->intake->fetch);
	}
	for (const Lane &l : lanes_) {
		if (!l.run)
			continue;
		const Run &r = *l.run;
		s += std::format("; request {} (lane {}): cache {} attempt {}", r.id.request.str(), l.k, r.work.kv.cache, r.work.attempt.number);
		if (!r.tokens.empty())
			s += std::format(", tokens of steps {} to {} ({})", r.tokens.begin()->first, r.tokens.rbegin()->first, r.tokens.size());
		if (r.work.kv.step)
			s += std::format(", step {} {}{}", r.work.kv.step->i, r.work.kv.step->running ? "running" : "waiting",
					 r.work.kv.step->waiting >= 0 ? std::format(" at all-reduce {}", r.work.kv.step->waiting) : "");
		fetching(r.in);
	}
	return s;
}

}	// namespace protocol
