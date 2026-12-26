// A node's process: its loop (what comes in is joined, replaced or put; then what it can do now, one action at a time),
// what it hears and says, what moves it (its shard, the coordinator's role) as every lane lets it, and where a
// request's run in a lane begins and ends. And where the coordinator's role (protocol/coordinator/coordinator.h) meets
// the node while it holds it: its polls go out as datagrams, what it decides of a lane is joined into what the lane is
// told, and a request it admits has a run. And where the owners of values (its weights, each lane's run, the request
// a coordinator takes in) meet the exchange (protocol/exchange/): it asks owner by owner, and a piece or an ask that
// comes goes to the owner it is of.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <format>

#include "protocol/node.h"

namespace protocol {

Node::Node(const Layout &l, const ModelShape &m, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st)
	: layout(l), terms(terms_of(s, m)), switches(switches_of(s)), times(timing_of(s, l.P, terms)), group(group_identity(l, terms, times)), verify(s.verify != 0), id(id), net(n), cmp(c), store(st), graph(l, terms),
	  peers(id, l, terms, times, graph), up(times, terms.link, switches.parity), sender(id, group, peers.ev, peers.roster, up, net, self_, now, counts_.datagrams_out, counts_.bytes_out), res(l, terms, id), weights(res, graph, terms, times, store),
	  logs_exchange(logs, graph, terms, times, store),
	  host_{ id, layout, terms, switches, times, verify, graph, res, cmp, store, net, run_counter, version_counter, counts_.steps_held_back, checkpoints_found, logs, lanes_ }, exchanges_((size_t)terms.lanes)
{
	lanes_.reserve((size_t)terms.lanes);
	for (int k = 0; k < terms.lanes; k++)
		lanes_.emplace_back(host_, k);
	for (const Lane &l : lanes_) {
		sender.lanes.push_back(Sender::Lane{ &l.told, &l.rec });
		peers.lanes.push_back(Peers::Lane{ &l.told, &l.rec });
	}
}

void Node::start(uint64_t t, Life life, const std::set<int> &stored, const std::set<int> &tables, const std::vector<StoredCheckpoint> &checkpointed)
{
	now = peers.ev.born = t;
	peers.ev.life = life;
	res.stored = std::set<int32_t>(stored.begin(), stored.end());
	res.tables = std::set<int32_t>(tables.begin(), tables.end());
	checkpoints_found.found(checkpointed, lanes(), store);
	logs.found(store.logs_held());
	res.shard = layout.home(id);
	period_at = meet_at = t;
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
	// an answer of a lane's run goes to the lane, if it is of the run as it is still (lane_of); then the node settles
	const auto to_lane = [&](Of of, auto &&answer) {
		if (Lane *l = lane_of(in.of, of)) {
			answer(*l);
			settle();
		}
	};
	switch (in.what) {
	case Computed::What::partial: to_lane(Of::step, [&](Lane &l) { l.partial_out(in.of.step, in.allreduce, std::move(in.bytes)); }); break;
	case Computed::What::sum: to_lane(Of::kv_cache, [&](Lane &l) { l.sum_out(in.of.step, in.allreduce, std::move(in.bytes)); }); break;
	case Computed::What::hidden: to_lane(Of::kv_cache, [&](Lane &l) { l.hidden_out(in.of.step, std::move(in.bytes)); }); break;
	case Computed::What::done: to_lane(Of::step, [&](Lane &l) { l.done(in.of.step, std::move(in.result)); }); break;
	case Computed::What::head:	// (of the shard whose weights made it, the one loaded then: lane_of)
		if (Lane *l = lane_of(in.of, Of::run); l && res.loaded >= 0) {
			exchange(*l).head_made(in.of.step, std::move(in.bytes), now);
			settle();
		}
		break;
	case Computed::What::kv_cache_lost: to_lane(Of::kv_cache, [&](Lane &l) { l.kv_cache_lost(); }); break;
	case Computed::What::snapshot:
		if (Lane *l = lane_of(in.of, Of::kv_cache); l && l->snapshot_ready(outside(*l), std::move(in.bytes)))
			settle();
		break;
	case Computed::What::loaded: loaded(in.of.load_epoch, in.ok); break;
	}
}

void Node::input(uint64_t t, Stored &&in)
{
	now = std::max(now, t);
	switch (in.what) {
	case Stored::What::checkpoint_read:
		if (Lane *l = lane_of(in.checkpoint)) {
			exchange(*l).checkpoint_read(in.checkpoint, in.ok, std::move(in.data), now);
			settle();
		}
		break;
	case Stored::What::checkpoint_written:
		if (Lane *l = lane_of(in.checkpoint))	// (of a run over meanwhile it was dropped with the run, and is no one's)
			l->run->cps.wrote(in.checkpoint);
		settle();
		break;
	case Stored::What::range_read:
		weights.read_done(in.range, in.ok, std::move(in.data), now);
		settle();
		break;
	case Stored::What::range_written:
		res.written(in.range, store);
		settle();
		break;
	case Stored::What::rows_read:
		if (Lane *l = lane_of_run(in.run)) {
			exchange(*l).rows_read(in.stage, in.step, in.ok, std::move(in.data), now);
			settle();
		}
		break;
	// (what it decides by which are written yet, how far its log is filled, Lane::fill_on, and whether its storage holds a
	// step back, Lane::compute_step, its next settling sees, a tick later at most: it does not settle for it)
	case Stored::What::log_written:
		if (Log *l = logs.find(in.log))
			l->wrote(in.value);
		break;
	// Read for who asked it, another node or a lane's own step. One its log holds that could not be read: what the node
	// says it holds it cannot give, and a log with a step missing is no log a KV cache past that step can be made
	// again from. The storage is taken as emptied, whole, and the process starts again as a node wiped comes back
	// (spec/2-decisions/whole: Unreadable)
	case Stored::What::log_read:
		if (!logs.read_done(in.log, in.value, in.ok)) {
			net.log(std::format("node {}: its storage could not read {} of a log it holds: to be emptied, and the process started again", id, in.value.str()));
			store.restart_emptied();
		}
		// (read for a step of a lane's, or for another node while a lane's step takes it too: the lane has it as one
		// that came of another)
		if (in.ok)
			for (Lane &l : lanes_)
				if (l.run && l.run->req && l.run->id.request == in.value.request && l.of_log(in.value) && !l.held(in.value))
					l.put(in.value, std::vector<char>(in.data));
		logs_exchange.read_done(in.value, in.ok, std::move(in.data), now);
		settle();
		break;
	}
}

void Node::message(int from, std::vector<char> &&bytes)
{
	// a piece of a value no step waits for, alone in its datagram: it tells nothing of its sender, and the node
	// settles for it only as take says
	if (Piece p; decode_bulk(bytes, group, p)) {
		if (!layout.is_node(from) || from == id || !graph.of_layout(p.name))
			return;
		counts_.datagrams_in++;
		if (take(p, from, peers.ev.life_heard(from)))	// (no stamp in it: the life it was heard in last)
			settle();
		return;
	}
	Datagram d;
	if (!decode(bytes, group, d))
		return;
	// a name that is none of the layout's values no node of the group says: the datagram is not one of its
	if (std::any_of(d.asks.begin(), d.asks.end(), [&](const Ask &a) { return !graph.of_layout(a.name); }) || (d.piece && !graph.of_layout(d.piece->name)) ||
	    std::any_of(d.answers.begin(), d.answers.end(), [&](const Answer &s) { return !graph.of_layout(s.name); }))
		return;
	d.from = from;
	counts_.datagrams_in++;
	// an echo of another process's stamp, of its incarnation or a later one: its storage was wiped (it gave the incarnation
	// again), and the others heard a process before it; it takes the incarnation after, which its storage keeps for its
	// next start
	if (peers.ev.wiped(d))
		store.incarnation_put(peers.ev.life.incarnation);
	peers.ev.own_echo(d);
	const bool back = hear(std::move(d));
	settle();
	// its roster and this one's differ, and no datagram went to it for what it sent: one goes, with this one's digest
	// and the entries it lacks (Roster::heard)
	if (back && peers.roster.due(from))
		sender.send(from, sender.head(from, -1, datagram_bytes));
}

void Node::tick()
{
	// a poll period's work: what walks the nodes heard, the coordinator's decisions among it (a node's work for a datagram
	// or a tick is the same at any number of nodes)
	if (now - period_at >= times.poll) {
		period_at = now;
		up.forget(now, peers.ev.timeout);
		peers.period(now);
		if (coordinator_)
			decide();
		else {
			peers.probe(res.shard, now, [&](int32_t x) { ask_about_itself(x); });
			hear_stage();
		}
	}
	if (coordinator_)
		coordinator_->polls_due(now, [&](int32_t x) { coordinator_->poll(sender, x, now); });
	// (before it settles, where it may take the coordinator's role over: a node that can do either fills the shard)
	const bool period = now - meet_at >= times.meet;
	if (period) {
		meet_at = now;
		fill_vacancy();
	}
	settle();
	// who was asked and did not answer: again. After what it lacks was asked for (settle): of them, the one a value is
	// asked of was asked with it
	peers.ev.repeat_unanswered_asks(now, [&](int32_t x) { ask_about_itself(x); });
	meet(period);
}

// A shard with no node there on it is filled by the nodes themselves: each works out who goes where (Peers::vacancy), and
// goes if it is the one. Most look at their own shard and no further: the lowest there stays. One to go waits for nothing
// but a word of the node that stays, that it is there; it asks it for that. What it has computed is in the logs, and its
// KV cache goes, in the midst of a step as well
void Node::fill_vacancy()
{
	mates = on_shard() ? peers.mates(res.shard, now) : Peers::Mates{};
	if (mates.lowest < 0)
		return;
	const int32_t q = peers.vacancy(now);
	if (q < 0)
		return;
	if (!spare()) {
		ask_about_itself(mates.lowest);
		return;
	}
	net.log(std::format("node {}: assigned shard {} (was {})", id, q, res.shard));
	leave(q);
	counts_.moves++;
}

void Node::leave(int32_t to)
{
	drop_kv_caches();
	res.shard = to;
	left_on = mates.said;
	mates = {};
}

// The next node of its turn through all the others is met (Peers::meet): the two rosters are made the same by what goes
// between them, and each is told how long ago the other knew each node alive
void Node::meet(bool period)
{
	if (const int32_t x = peers.meet(now, period); x >= 0) {
		Datagram d = sender.head(x, -1, datagram_bytes);
		d.asking = d.meeting = true;
		peers.met_by(sender.send(x, std::move(d)));
	}
}

void Node::tell_ago(int32_t x)
{
	for (size_t from = 0; from < (size_t)layout.N; from += ago_most) {
		Datagram d = sender.head(x, -1, header_most);
		d.ago_from = (uint16_t)from;
		d.ago = peers.ev.ago((int32_t)from, id, now);
		sender.send(x, std::move(d));
	}
}

// A node on a shard fills its log by what the nodes of its stage say of theirs now (Lane::fill): a poll period's, what
// each lane goes by is read of them all anew (RunExchange::log_heard), so that what a node said and says no more (its
// storage emptied since) is gone by no longer than that
void Node::hear_stage()
{
	if (!on_shard())
		return;
	const Sources src = sources();
	for (Lane &l : lanes_)
		if (l.run) {
			RunExchange &x = exchange(l);
			x.log_heard = src.log_heard(x.reading());
		}
}

// ---- what it hears

bool Node::hear(Datagram &&d)
{
	const bool node = layout.is_node(d.from);
	if (d.from == id || (!node && !layout.is_requester(d.from)))
		return false;
	for (const Section &s : d.sections)
		if (!node)
			hear_requester(s);
		else if (s.lane < lanes_.size())
			hear_told(lanes_[s.lane], s.told);
	// what it says of itself and of the lanes, and what it tells of the roster (Peers::hear); the nodes no longer taken
	// as absent by it, a coordinator asks at once
	bool back = false;
	for (int32_t x : peers.hear(d, now, back))
		if (coordinator_)
			coordinator_->poll_now.insert(x);
	// another keeps an entry of this node of a life not earlier than its own: its storage was wiped, as by such an echo
	// (message)
	if (const std::optional<Life> &other = peers.roster.other_life(); other && peers.ev.outlived(*other))
		store.incarnation_put(peers.ev.life.incarnation);
	if (d.piece)
		take(*d.piece, d.from, d.stamp.life);
	// what it says of the values this node asked it for: to each owner that asks for one
	if (!d.answers.empty()) {
		const Link &l = peers.ev.link(d.from);
		const std::array<uint64_t, classes> apart{ times.sends_one(l, Class::step), times.sends_one(l, Class::bulk), times.sends_one(l, Class::spare) };
		for (const Answer &s : d.answers)
			owners([&](Owner &o) {
				if (o.takes(s.name))
					o.in.answered(s, d.from, d.stamp, d.echo.t, apart);
			});
	}
	if (d.asking || !d.asks.empty())
		answer(d);
	if (node && peers.met_answers(d))
		tell_ago(d.from);
	return back;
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
// it decides waits for its answer, or a timeout again (Evidence::settled_on)
void Node::hear_told(Lane &l, const Told &t)
{
	const Told before = l.told;
	tell(l, t);
	if (coordinator_ && Coordinator::decided_by_another(before, l.told))
		for (int32_t x : peers.forget_absences(now))
			coordinator_->poll_now.insert(x);
}

void Node::ask_about_itself(int32_t x)
{
	if (x == id || (!layout.is_node(x) && !peers.ev.heard_of(x)))	// (a requester's address comes with what it sends)
		return;
	if (coordinator_) {
		coordinator_->poll(sender, x, now);
		return;
	}
	Datagram d = sender.head(x, -1, datagram_bytes);
	d.asking = true;
	sender.send(x, std::move(d));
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
	s.coordinator = coordinator_ ? id : peers.coordinator(now);
	if (s.coordinator >= 0 && s.coordinator != id)
		s.coordinator_age = peers.heard_ago(s.coordinator, now);
	return s;
}

// ---- what it lacks and takes of others, and what others ask of it (protocol/exchange/)

// What it lacks is asked for, owner by owner; the asks to a node go together (Asking)
void Node::ask()
{
	const Sources src = sources();
	Asking asking(src, sender);
	const auto ask_of = [&](Owner &o, const std::vector<Peers::Changed> &heard, const std::vector<int32_t> &spoke) {
		if (!o.asks())
			return;
		o.say_wants(src, heard, spoke);
		asking.ask(o);
	};
	weights.first = mates.first_copy();
	weights.pressed = false;
	if (weights.one_more_copy())
		request_owners([&](Owner &o) { weights.pressed = weights.pressed || o.in.asks_as(Class::bulk); });
	ask_of(weights, {}, {});	// (what it asks goes by no node's word kept)
	// the nodes of which what is heard is other than when it last settled: as they said, or by time alone; and the
	// endpoints heard since
	const std::vector<Peers::Changed> heard = peers.take_changed(now);
	const std::vector<int32_t> spoke = peers.take_spoke();
	request_owners([&](Owner &o) { ask_of(o, heard, spoke); });
	asking.send();
}

// A piece goes to who lacks its value, by its name: each owner that takes it (Owner::takes); one of a request in no
// lane here goes nowhere. Whether there is anything to settle for (take_piece)
bool Node::take(const Piece &p, int32_t from, const Life &life)
{
	counts_.pieces_in++;
	bool taken = false, settles = false;
	owners([&](Owner &o) {
		if (o.takes(p.name) && take_piece(o, p, from, life, now, switches.last_window_once, settles))
			taken = true;
	});
	counts_.pieces_unused += !taken;
	return settles;
}

// Each ask goes to the owner its name is asked of (asked_of), which answers it (Giving::answer); the asker is answered
// at once that it was heard (what it is given waits for the link up), and of each value it asked for, how it is here
// (Answer): held, behind so much; being read; not held (what is asked of no owner here: not held)
void Node::answer(const Datagram &d)
{
	const Giving g = giving();
	std::vector<Answer> said;	// of each value once: its asks, one a run of pieces missing, come one after another
	for (const Ask &a : d.asks) {
		Answer s{ a.name };
		if (Owner *o = asked_of(a.name, a.of))
			s = g.answer(*o, a, d.from, d.echo.t);
		if (said.empty() || said.back().name != a.name)
			said.push_back(s);
		else if (s.held)
			said.back() = said.back().held && !said.back().reading && (s.reading || said.back().ahead <= s.ahead) ? said.back() : s;
		else if (!said.back().held)
			said.back().kept = said.back().kept || s.kept;
	}
	if (d.meeting && layout.is_node(d.from))
		tell_ago(d.from);
	else if (d.asking) {
		const int first = d.asks.empty() ? -1 : lane_of(d.asks.front().name.request);
		const size_t room = said.empty() ? 0 : 1 + answer_bytes * said.size();	// (fewer than the bytes the asks took)
		Datagram back = coordinator_ ? coordinator_->tells(sender, d.from, first, now, datagram_bytes - room) : sender.head(d.from, first, datagram_bytes - room);
		while (!said.empty() && header_size(back) + 1 + answer_bytes * said.size() > datagram_bytes)	// (a first section larger than that)
			said.pop_back();
		back.answers = std::move(said);
		sender.send(d.from, std::move(back));
	}
}

// The owner a name is asked of: of no request, the process's weights, if they are what a storage holds. Of a request:
// a lane it is in that holds it in memory; else its logs, if one holds it (written or being written; a slice: the
// whole it is cut of), whatever lane its request is in or none; else a lane its request is in. What is of a request in no lane here and in no log it does
// not have, and will not
Owner *Node::asked_of(const Name &n, Class of_class)
{
	if (!n.request)
		return in_storage(n) ? &weights : nullptr;
	RunExchange *of = nullptr;
	for (Lane &l : lanes_)
		if (l.run && l.told.request() == n.request && (!of || !of->to_give(n, of_class)))
			of = &exchange(l);
	if ((!of || !of->to_give(n, of_class)) && (logs_exchange.holds(n) || logs_exchange.stores(n)))
		return &logs_exchange;
	return of;
}

// who waited for what an owner makes no more is told so, by what the node says of itself: its record says what it
// holds instead
void Node::tell_no_more(const std::set<int32_t> &askers, int lane)
{
	for (int32_t x : askers)
		sender.send(x, sender.head(x, lane, datagram_bytes));
}

// What waits for its link up leaves (Uplink::drain): but what is for a node taken as absent. A piece no step
// waits for goes alone in its datagram, with no stamp (encode_bulk); a step's with what the node tells
void Node::drain()
{
	up.drain(
		now, tick_ns(), [&](int32_t to) { return peers.ev.absent(to, now); },
		[&](int32_t to, Piece &&piece, bool bulk) -> uint64_t {
			if (bulk) {
				sender.send_bulk(to, piece);
				return 0;
			}
			Datagram d = sender.head(to, lane_of(piece.name.request), header_most);
			d.piece = std::move(piece);
			return sender.send(to, std::move(d));
		});
	// what left makes room for what is next to be read for others
	for (Lane &l : lanes_)
		if (l.run)
			exchange(l).read(now);
	logs_exchange.read(now);
	weights.read(now);
}

// ---- what it does now

void Node::settle()
{
	while (next()) {
	}
	for (Lane &l : lanes_)
		if (l.run) {
			l.note_stopped(now);
			l.store_snapshots(outside(l));
		}
	retain();
	for (Lane &l : lanes_)
		if (l.run)
			exchange(l).make();
	self_ = make_self();
	for (Lane &l : lanes_) {
		l.rec = l.record();
		l.rec.stuck = l.run && exchange(l).says_stuck();
	}
	// its entry in the roster: where it is, what its storage holds, and the shards it is to be asked for what is made
	// there though it is on them no more. Those of the stages it has a log of, by the logs its storage holds, a process
	// started again having them as the one before: each shard whose parts of the handoff one has, and of one with none
	// (the last stage's, or one filled alone) the stage's first, for the stage is what is asked for what its nodes log
	// alike; and those of the checkpoints the layout does not have its storage hold
	std::vector<int32_t> holds;
	const auto of_its_own = [&](int g) { return layout.stage(layout.home(id)) == g || (res.shard >= 0 && layout.stage(res.shard) == g); };
	for (const auto &[log, l] : logs.all()) {
		const std::vector<int32_t> made = l.shards();
		holds.insert(holds.end(), made.begin(), made.end());
		if (made.empty() && !l.empty() && !of_its_own(log.stage))
			holds.push_back(layout.shard(log.stage, 0));
	}
	for (const Lane &l : lanes_)
		for (const auto &[q, c] : l.rec.stored)
			if (!layout.stores_weights(id, OffLayout{}, q))
				holds.push_back(q);
	peers.roster.own(peers.ev.life, role() ? -1 : res.shard, self_.storage, std::move(holds));
	if (coordinator_) {			// what it just decided, told at once
		const std::set<int32_t> now_ = std::move(coordinator_->poll_now);
		coordinator_->poll_now.clear();
		for (int32_t x : now_)
			coordinator_->poll(sender, x, now);
	}
	const Giving g = giving();
	for (Lane &l : lanes_)
		if (l.run)
			tell_no_more(g.kept(exchange(l), exchange(l).take_held_changed()), l.k);
	tell_no_more(g.kept(weights, weights.reads.take_came()), -1);
	tell_no_more(g.kept(logs_exchange, logs_exchange.reads.take_came()), -1);
	ask();
	drain();
}

bool Node::next()
{
	for (Lane &l : lanes_)					// Follow: a coordinator's too
		if (l.run && l.follow()) {
			// what was coming of a step's value is of the attempt before. The request, its tokens and its snapshots are
			// the same bytes in every attempt, and what is coming of them stays
			exchange(l).in.comes_no_more([](const auto &kv) { return kv.first.kind != Kind::request && kv.first.kind != Kind::token && kv.first.kind != Kind::snapshot; });
			return true;
		}
	if (coordinator_) {
		// StepDown: a coordinator before it in the order is heard. It is on its home shard again (TakeOver)
		if (const int32_t c = peers.coordinator_before(now); c >= 0) {
			net.log(std::format("node {}: steps down for {}", id, c));
			coordinator_.reset();
			return true;
		}
		if (coordinator_->take_in(lanes_told(), now))
			return true;
	} else if (peers.take_over_ok(now) && spare()) {
		// TakeOver: no coordinator believed, and it can be spared: it leaves its shard at once. Under the role it
		// serves none; the shard it is on once it steps down is its home, as of a process that starts
		net.log(std::format("node {}: takes the coordinator's role over", id));
		leave(layout.home(id));
		coordinator_.emplace(id, self_, layout, terms, peers.ev, graph, net, now);
		counts_.take_overs++;
		return true;
	} else if (res.to_load()) {				// its shard's weights, which its storage holds
		drop_kv_caches();
		res.load(cmp);
		return true;
	}
	// What its storage is to hold and does not (Residence::pull), whatever its node does: the storage is the device's, and
	// under the coordinator's role it is counted, asked and given of as any other
	if (res.pull())
		return true;
	if (coordinator_ || res.loaded != res.shard)		// a step is computed on a shard, with its weights loaded
		return false;
	for (Lane &l : lanes_)					// each lane's own, as if its request were alone
		if (l.run && l.run->req) {
			std::optional<Name> rows;	// its next step's, lacked
			if (l.next(outside(l), rows))
				return true;
			// its rows, which its own storage holds though its weights were loaded with no tables there: read as for
			// any node that asks them (make_for), no node asked
			if (rows && exchange(l).makes_on_demand(*rows) && !exchange(l).out.jobs.count(*rows)) {
				giving().make_for(exchange(l), *rows, id, Class::step);
				return true;
			}
		}
	return false;
}

// A lane is told (Lane::tell); when its run ends or one begins, what the node asks and gives of the run goes with it,
// and is made with it
void Node::tell(Lane &l, const Told &t)
{
	if (!l.tell(t))
		return;
	std::optional<RunExchange> &x = exchanges_[(size_t)l.k];
	if (x)
		giving().over(*x);
	if (l.run)
		x.emplace(l, peers, self_);	// (in place of the one of the run before)
	else
		x.reset();
}

void Node::drop_kv_caches()
{
	for (Lane &l : lanes_)
		if (l.run)
			l.drop_kv_cache();
}

// Retains, of every lane (Lane::retain: its values, its snapshots, its checkpoints in the storage); and what it made for
// others, once no one asks
void Node::retain()
{
	for (Lane &l : lanes_)
		if (l.run) {
			l.retain(outside(l));
			giving().expire(exchange(l).out, l.run->values);
		}
}

// ---- its shard's weights

void Node::loaded(uint32_t epoch, bool ok)
{
	if (!res.answered(epoch, ok))
		return;
	if (ok)
		net.log(std::format("node {}: ready on shard {}", id, res.loaded));
	settle();
}

// ---- what moves it

// Spare: it can leave its shard. A node there on it with a lower id said that it is on it (Peers::mates), whatever the
// lanes: what a KV cache let go of had made is in the logs
bool Node::spare() const
{
	return mates.said >= 0;
}

// ---- the coordinator's role, while it holds it

// Its decisions, each poll period: of each lane's request, as if it were alone (a request it does not have yet is left
// as it is), joined into what the lane is told; whether the requesters of those in the lanes are there; of the request
// that waits (Admit); and which requests done every node knows of
void Node::decide()
{
	for (Lane &l : lanes_) {
		if (l.run && l.run->req) {
			Told told = l.told;
			const Coordinator::Decided d = coordinator_->decide_on(l.k, told, l.rec, l.run->steps, now, sender.stamp());
			counts_.checkpoints_completed += d.checkpoints_completed;
			counts_.recomputations += d.recomputations;
			tell(l, told);
		}
		if (peers.requester_due(l.told, now))
			coordinator_->poll(sender, l.told.request().requester, now);
	}
	admit();
	coordinator_->find_over(lanes_told(), now);
}

// Admission (Coordinator::admit): the request it admits is told to its lane, where it has a run from then on
void Node::admit()
{
	std::optional<Coordinator::Admitted> in = coordinator_->admit(lanes_told(), now);
	if (!in)
		return;
	Lane &l = lanes_[(size_t)in->lane];
	tell(l, in->told);
	l.put(request_name(in->told.request()), std::move(in->request));
	counts_.admissions++;
}

std::vector<const Told *> Node::lanes_told() const
{
	std::vector<const Told *> out;
	for (const Lane &l : lanes_)
		out.push_back(&l.told);
	return out;
}

// ---- its lanes

Lane *Node::lane_of_run(uint32_t run_no)
{
	for (Lane &l : lanes_)
		if (l.run && l.run->id.no == run_no)
			return &l;
	return nullptr;
}

Lane *Node::lane_of(const Ticket &t, Of of)
{
	Lane *l = t.load_epoch == res.epoch ? lane_of_run(t.run) : nullptr;
	if (!l || of == Of::run)
		return l;
	const KvCache &kv = l->run->work.kv;
	if (t.kv_cache != kv.version || (of == Of::step && (!kv.step || kv.step->i != t.step)))
		return nullptr;
	return l;
}

Lane *Node::lane_of(const CheckpointId &c)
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
	uint64_t b = 0;
	owners([&](const Owner &o) { b += o.held_bytes(); });
	// ... and what its storage has not written yet, the bytes of which no lane's memory shares any more
	for (const auto &[id, log] : logs.all())
		for (const auto &[n, bytes] : log.putting())
			if (std::none_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) { return l.run && l.run->values.held(n); }))
				b += bytes;
	return b;
}

Node::HeldMost Node::held_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b, uint64_t checkpoint)
{
	const uint64_t lanes = (uint64_t)t.lanes, askers = 2 * (uint64_t)layout.P + 1;
	HeldMost h;
	h.values = request_values_most(layout, t, tokens, b);
	h.checkpoints = checkpoints_held_most(layout, t, checkpoint);
	h.serving = lanes * (Give::made_most(layout, tokens, b, checkpoint) + askers * Uplink::outbox_most(times, t.link, Give::names_asked)) + WeightsExchange::read_most(t) +
		    LogsExchange::read_most(t);
	const size_t stored = Give::stored_most(t, times);	// (of the weights, of the logs, and of each lane)
	h.tables = Peers::held_most(layout, t) + Graph::held_most(layout) + 2 * Give::awaited_most({ stored, 0 }) +
		   lanes * Give::awaited_most({ stored, Give::to_make_most(layout, t) }) + Uplink::gave_most(times, t.link);
	h.pulled = Residence::held_most(t);
	return h;
}

std::string Node::waits() const
{
	std::string s = std::format("node {}: shard {}{}", id, res.shard, res.loaded == res.shard ? "" : " (not loaded)");
	if (coordinator_)
		s += " (the coordinator)";
	s += weights.waits(now);
	if (coordinator_ && coordinator_->intake)
		s += coordinator_->intake->waits(now);
	for (const Lane &l : lanes_)
		if (l.run)
			s += exchange(l).waits(now);
	return s;
}

}	// namespace protocol
