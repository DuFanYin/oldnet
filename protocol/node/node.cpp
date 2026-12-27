// A node's loop: each input goes where it belongs, then the node does what it can now, one action at a time (settle),
// and asks for what it lacks; where a run in its lane begins and ends; what moves the node to another shard. What it
// hears and says is in talk.cpp.
#include <algorithm>
#include <cstdio>
#include <format>

#include "protocol/node/node.h"

namespace protocol {

namespace {

Env env_of(const Layout &l, const ModelShape &m, const Settings &s, int id)
{
	const Terms terms = terms_of(s, m);
	const Timing times = timing_of(s, l.P, terms);
	return Env(id, l, terms, times, group_identity(l, terms, times));
}

}	// namespace

Node::Node(const Layout &l, const ModelShape &m, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st)
	: env(env_of(l, m, s, id)), layout(env.layout), terms(env.terms), switches(switches_of(s)), times(env.times), group(env.group), verify(s.verify != 0), id(id), net(n), cmp(c), store(st),
	  verifier_(verify, [this](const std::string &what) { std::fputs(std::format("node {}: {}\n", this->id, what).c_str(), stderr); }), peers(env, changes_.peers), up(times, env.own, switches.parity ? times.run(env.own) : 0, terms.range_bytes),
	  res(env), headers(logs, st, terms.n_ctx, changes_.header),
	  told_(l.N),
	  lane_(env, verifier_, res, cmp, store, logs, headers, changes_),
	  holdings_(env, lane_, headers, logs, res, peers.placement, store, changes_), giver_(env, verifier_, peers.ev, up, holdings_),
	  asker_(env, verifier_, peers.ev, peers.placement, peers.hearsay, res, store, headers, lane_, changes_)
{
	// the optimizations it runs with
	if (switches.asks_kept) {
		giver_.attach(&kept_asks_.emplace(env, verifier_, holdings_));
		asker_.attach(&left_asks_.emplace(env, peers.ev, lane_, headers, asker_));
	}
}

void Node::start(uint64_t t, Life life, const std::set<int> &stored, const std::set<int> &tables)
{
	now = t;
	peers.begins(t, life);
	res.found(stored, tables);
	const std::vector<StoredLog> held = store.logs_held();
	logs.found(held);
	headers.found(store.marks_held(), held);
	res.moves_to(layout.home(id));
	period_at = meet_at = t;
	settle();	// it goes on from what its storage holds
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
	// an answer for the lane's run goes to the lane if what it was asked in still stands (stands); then the node
	// settles
	const auto to_lane = [&](Of of, auto &&answer) {
		if (stands(in.of, of)) {
			answer(lane_);
			settle();
		}
	};
	switch (in.what) {
	case Computed::What::partial: to_lane(Of::step, [&](Lane &l) { l.partial_out(in.of.step, in.allreduce, std::move(in.bytes)); }); break;
	case Computed::What::sum: to_lane(Of::kv_cache, [&](Lane &l) { l.sum_out(in.of.step, in.allreduce, std::move(in.bytes)); }); break;
	case Computed::What::hidden: to_lane(Of::kv_cache, [&](Lane &l) { l.hidden_out(in.of.step, std::move(in.bytes)); }); break;
	case Computed::What::done: to_lane(Of::step, [&](Lane &l) { l.done(in.of.step, std::move(in.result)); }); break;
	case Computed::What::head:	// (of the shard whose weights made it, the one loaded then: stands)
		if (stands(in.of, Of::run) && res.loaded() >= 0) {
			lane_.put_made(jobs_->head_made(in.of.step, now), std::move(in.bytes));
			settle();
		}
		break;
	case Computed::What::kv_cache_lost: to_lane(Of::kv_cache, [&](Lane &l) { l.drop_kv_cache(); }); break;
	case Computed::What::loaded: loaded(in.of.load_epoch, in.ok); break;
	}
}

void Node::input(uint64_t t, Stored &&in)
{
	now = std::max(now, t);
	switch (in.what) {
	case Stored::What::range_read:
		if (!in.ok && res.holds(in.range)) {
			storage_failed();
			break;
		}
		holdings_.weights_read(in.range, in.ok, std::move(in.data), now);
		settle();
		break;
	case Stored::What::range_written:
		res.written(in.range, store);
		settle();
		break;
	case Stored::What::rows_read:
		if (!in.ok)	// (whichever run asked for them)
			storage_failed();
		else if (runs(in.run)) {
			const Name rows = rows_name(lane_.request(), in.stage, in.step);
			jobs_->made(rows, now);
			lane_.put_made(rows, std::move(in.data));
			settle();
		}
		break;
	// No settle for it: what the node decides by which values are written (how far its log is filled,
	// Lane::fill; whether its storage holds a step back, Lane::compute_step) is seen at its next settle, a tick
	// later at most.
	case Stored::What::log_written:
		if (Log *l = logs.find(in.log))
			l->wrote(in.value);
		else if (headers.wrote(in.log, in.value))	// its last token: no more of the request to compute
			settle();
		break;
	case Stored::What::mark_written:
		if (headers.wrote(in.mark))
			told_.mark_written(in.mark.request.requester);
		break;
	// read for who asked it, another node or the lane's own step
	case Stored::What::log_read:
		if (!(of_header(in.log) ? headers.read_done(in.value, in.ok, in.data) : logs.read_done(in.log, in.value, in.ok)))
			storage_failed();
		// (read for a step of the lane's, or for another node while the lane's step takes it too)
		if (in.ok)
			lane_.read_from_log(in.value, in.data);
		holdings_.log_read(in.value, in.ok, std::move(in.data), now);
		settle();
		break;
	}
}

// A value its storage holds could not be read: what the node says it holds it cannot give, and a log with a
// step missing is no log a KV cache past that step can be made again from. The storage is taken as emptied, whole, and
// the process starts again as a node wiped comes back (spec/2-decisions/whole: Unreadable)
void Node::storage_failed()
{
	store.restart_emptied();
}

void Node::tick()
{
	// Once per poll period: the work that walks every node heard. (For a datagram, or any other tick, a node's work
	// is the same at any number of nodes.)
	if (now - period_at >= times.poll) {
		period_at = now;
		up.forget(now, peers.ev.timeout);
		peers.period(now);
	}
	told_.tick(now, times.poll);
	const bool period = now - meet_at >= times.meet;
	if (period) {
		meet_at = now;
		fill_vacancy();
	}
	settle();
	// The nodes asked about themselves that did not answer are asked again. After settle, which asks for what the
	// node lacks: of them, the one a value is asked of was asked with it.
	peers.repeat_unanswered_asks(now, [&](int32_t x) { ask_about_itself(x); });
	meet(period);
}

void Node::loaded(uint32_t epoch, bool ok)
{
	if (res.answered(epoch, ok))
		settle();
}

// ---- what it does now

void Node::settle()
{
	while (next()) {
	}
	if (lane_.run()) {
		lane_.note_stopped(now);
		lane_.note_filled(asker_.holders().log_heard());
		retain();
		jobs_->begin();
	}
	list_itself();
	self_ = make_self();
	lane_.keep_record();
	// What changed since it last settled is taken of the change list here, each list once, at these points in this
	// order, and nowhere else. `held` has two readers, the asks kept (kept) and what the run wants (ask): both read
	// this one copy. The nodes heard are taken after the asks kept are looked at: taking them writes who is gone
	// into the placement, which those read.
	Changes since;
	if (lane_.run()) {
		// the run's values, then what came into its header's memory
		since.held = Changes::take(changes_.held);
		for (const Name &n : Changes::take(changes_.header))
			since.held.push_back(n);
		tell_no_more(giver_.kept(Holding::run, since.held, self_, now));
	}
	tell_no_more(giver_.kept(Holding::weights, Changes::take(changes_.read_weights), self_, now));
	tell_no_more(giver_.kept(Holding::logs, Changes::take(changes_.read_logs), self_, now));
	since.peers = peers.take_changed(now);	// as they said, or by time alone
	since.put = Changes::take(changes_.put);
	since.coming = Changes::take(changes_.coming);
	say(asker_.ask(since, mates.first_copy(), now));
	drain();
}

bool Node::next()
{
	if (choose())
		return true;
	if (res.to_load()) {				// its shard's weights, which its storage holds
		drop_kv_cache();
		res.load(cmp);
		return true;
	}
	// What its storage is to hold and does not (Residence::pull), whatever its node does: the storage is the
	// device's
	if (res.pull())
		return true;
	if (res.loaded() != res.shard())		// a step is computed on a shard, with its weights loaded
		return false;
	if (!lane_.head())
		return false;
	std::optional<Name> rows;	// the rows its next step lacks
	if (lane_.next(rows))
		return true;
	// its rows, which its own storage holds though its weights were loaded with no tables there: read as for
	// any node that asks them, no node asked
	return rows && jobs_->for_own_step(*rows, now);
}

// The lane computes the first request of those to compute (Headers::first), whatever step it is at: when another comes
// before it, that one is taken up, and this one waits in the queue, its logs kept. That drops its KV cache, so it is
// done only once a timeout has shown that the other is not computed elsewhere already. With none to compute, the
// one it has stays until it is over: it lacks tokens that a node there has. true: its run ended or one began; what the
// node asks and gives of the run is dropped with it, and created with the new one.
bool Node::choose()
{
	const bool has_steps = lane_.run() && lane_.run()->kv.cache >= 0;	// in its KV cache; an empty one costs nothing to drop
	const std::optional<RequestId> kept = has_steps ? std::optional(lane_.request()) : std::nullopt;
	std::optional<RequestId> r = headers.first([this](int32_t x) { return is_there(x); }, kept, now, times.timeout);
	if (!r && headers.unfinished(lane_.request()))
		r = lane_.request();
	if (!lane_.tell(r))
		return false;
	changes_.run_over();
	// what goes with the run, and is made with one: in this one place
	if (lane_.run())
		jobs_.emplace(lane_, cmp, store);
	else
		jobs_.reset();
	holdings_.run_changed(jobs_ ? &*jobs_ : nullptr);
	giver_.run_changed();
	asker_.run_changed(jobs_ ? &*jobs_ : nullptr);
	return true;
}

void Node::drop_kv_cache()
{
	if (lane_.run())
		lane_.drop_kv_cache();
}

// Lets go of what the lane's run need not keep (Lane::retain), and of what it made for others once no one has asked for
// it for a timeout.
void Node::retain()
{
	lane_.retain(jobs_->heads_asked(), jobs_->changes());
	lane_.drop_made(jobs_->expire(now, peers.ev.timeout, verifier_));
}

bool Node::stands(const Ticket &t, Of of) const
{
	if (t.load_epoch != res.epoch() || !runs(t.run))
		return false;
	const KvCache &kv = lane_.run()->kv;
	return of == Of::run || (t.kv_cache == kv.version && (of == Of::kv_cache || (kv.step && kv.step->i == t.step)));
}

// ---- what moves it

// A vacant shard is filled by the nodes themselves: each works out who goes where and whether it is the one to go, on
// the word of the node that stays on its shard, said since it was matched (shard_to_fill); a node that waits for that
// word asks for it, once a meeting period; the word heard, it is judged again at once (Node::hear). What it has
// computed is in the logs; its KV cache is dropped, in the middle of a step as well.
void Node::fill_vacancy()
{
	const ToFill f = shard_to_fill(env, peers.ev, peers.hearsay, peers.placement, peers.roster, res.shard(), now, matched);
	mates = f.mates;
	if (f.ask >= 0)
		ask_about_itself(f.ask);
	if (f.to < 0)
		return;
	leave(f.to);
	counts_.moves++;
}

void Node::leave(int32_t to)
{
	drop_kv_cache();
	res.moves_to(to);
	left_on = mates.said;
	mates = {};
	matched = {};
}

// ---- what is read of it

NodeState Node::state() const
{
	NodeState s;
	s.shard = self_.shard;
	s.loaded = self_.loaded;
	s.stored.assign(res.stored().begin(), res.stored().end());
	if (res.pulled() && res.pulled()->unit.kind == Kind::weights)
		s.pull = NodeState::Pull{ res.pulled()->unit.at, res.pulled()->done, res.pulled()->ranges };
	s.request = lane_.request();
	s.kv_cache = lane_.run() ? lane_.run()->kv.version : 0;
	s.rec = lane_.record();
	return s;
}

std::string Node::waits() const
{
	std::string s = std::format("node {}: shard {}{}", id, res.shard(), res.loaded() == res.shard() ? "" : " (not loaded)");
	s += asker_.waits(Holding::weights, now);
	if (lane_.run())
		s += lane_.waits() + asker_.waits(Holding::run, now);
	return s;
}

// ---- what it holds: the bytes it holds now, and the most it may hold, each part's own most added up

uint64_t Node::held_bytes() const
{
	uint64_t b = headers.held_bytes() + holdings_.held_bytes() + asker_.held_bytes() + (lane_.run() ? lane_.run()->values.bytes() : 0);
	// ... and what its storage has not written yet, the bytes of which the lane's memory shares no more
	for (const auto &[id, log] : logs.all())
		for (const auto &[n, bytes] : log.putting())
			if (!lane_.run() || !lane_.run()->values.held(n))
				b += bytes;
	return b;
}

Node::HeldMost Node::held_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b)
{
	const uint64_t askers = 2 * (uint64_t)layout.P + 1;
	HeldMost h;
	h.values = request_values_most(layout, t, tokens, b);
	h.serving = Give::made_most(layout, tokens, b) + askers * Uplink::outbox_most(times, t.link, Give::names_asked) + Holdings::read_most(t);
	const size_t stored = Give::stored_most(t.link, times.ask_again(t.link));	// (of the weights, of the logs, and of the lane)
	h.tables = Peers::held_most(layout, t) + Placement::held_most(layout) + Far::held_most(layout.N) + Slots::held_most(t.link.givers_at_once()) + 3 * Give::held_most(stored) +
		   KeptAsks::held_most(layout, t) + Uplink::gave_most(times, t.link) + Headers::held_most(t.n_ctx, t.requesters_heard) + Told::held_most(layout.N, t.requesters_heard);
	h.tables += Asker::held_most(layout, t, tokens) + LeftAsks::held_most(layout, Asker::names_most(layout, t, tokens));
	h.pulled = Residence::held_most(t);
	return h;
}

}	// namespace protocol
