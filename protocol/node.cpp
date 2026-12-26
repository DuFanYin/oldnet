// A node's process: its loop (what comes in is joined, replaced or put; then what it can do now, one action at a time),
// what it hears and says, what moves it to another shard, and where a
// request's run in its lane begins and ends. And where the owners of values (its weights, its logs and
// headers, the lane's run) meet the exchange (protocol/exchange/): it asks owner by owner, and a piece or an ask that
// comes goes to the owner it is of.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <format>

#include "protocol/node.h"

namespace protocol {

namespace {

// What is said of a node's shards is of the layout's: the one it is on, those its storage holds besides (a bit each, no
// byte past the last shard's), those it left (ascending, as a datagram has them)
bool of_layout(const Layout &l, int32_t shard, const OffLayout &storage, const std::vector<int32_t> &left = {})
{
	const std::vector<uint8_t> &more = storage.more;
	const size_t past = more.empty() ? 0 : 8 * (more.size() - 1) + (size_t)std::bit_width(more.back());	// one past the last it holds besides
	return shard < l.S && more.size() <= ((size_t)l.S + 7) / 8 && past <= (size_t)l.S && (left.empty() || left.back() < l.S);
}

}	// namespace

Node::Node(const Layout &l, const ModelShape &m, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st)
	: layout(l), terms(terms_of(s, m)), switches(switches_of(s)), times(timing_of(s, l.P, terms)), group(group_identity(l, terms, times)), verify(s.verify != 0), id(id), net(n), cmp(c), store(st), graph(l, terms),
	  peers(id, l, terms, times, graph, lane_.request), up(times, terms.link, switches.parity, terms.range_bytes),
	  sender(id, group, peers.ev, peers.roster, up, net, self_, lane_.request, lane_.rec, now, counts_.datagrams_out, counts_.bytes_out), res(l, terms, id), headers(logs, st, terms.n_ctx),
	  weights(res, graph, terms, times, store), logs_exchange(logs, headers, graph, terms, times, store),
	  host_{ id, layout, terms, switches, times, verify, graph, res, cmp, store, net, run_counter, version_counter, counts_.steps_held_back, logs, headers }, lane_(host_)
{
	sender.says = [this](int32_t to, Datagram &d) { speak_of(to, d); };
}

void Node::start(uint64_t t, Life life, const std::set<int> &stored, const std::set<int> &tables)
{
	now = peers.ev.born = t;
	peers.ev.life = life;
	res.stored = std::set<int32_t>(stored.begin(), stored.end());
	res.tables = std::set<int32_t>(tables.begin(), tables.end());
	const std::vector<StoredLog> held = store.logs_held();
	logs.found(held);
	headers.found(store.marks_held(), held);
	res.shard = layout.home(id);
	period_at = meet_at = t;
	settle();	// (it goes on where its storage is)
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
	// an answer of the lane's run goes to the lane, if it is of the run as it is still (stands); then the node settles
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
		if (stands(in.of, Of::run) && res.loaded >= 0) {
			exchange_->head_made(in.of.step, std::move(in.bytes), now);
			settle();
		}
		break;
	case Computed::What::kv_cache_lost: to_lane(Of::kv_cache, [&](Lane &l) { l.kv_cache_lost(); }); break;
	case Computed::What::loaded: loaded(in.of.load_epoch, in.ok); break;
	}
}

void Node::input(uint64_t t, Stored &&in)
{
	now = std::max(now, t);
	switch (in.what) {
	case Stored::What::range_read:
		weights.read_done(in.range, in.ok, std::move(in.data), now);
		settle();
		break;
	case Stored::What::range_written:
		res.written(in.range, store);
		settle();
		break;
	case Stored::What::rows_read:
		if (runs(in.run)) {
			exchange_->rows_read(in.stage, in.step, in.ok, std::move(in.data), now);
			settle();
		}
		break;
	// (what it decides by which are written yet, how far its log is filled, Lane::fill_on, and whether its storage holds a
	// step back, Lane::compute_step, its next settling sees, a tick later at most: it does not settle for it)
	case Stored::What::log_written:
		if (Log *l = logs.find(in.log))
			l->wrote(in.value);
		else if (headers.wrote(in.log, in.value))	// its last token: nothing of the request is to be computed
			settle();
		break;
	case Stored::What::mark_written:
		headers.wrote(in.mark);
		break;
	// Read for who asked it, another node or the lane's own step. One its log holds that could not be read: what the node
	// says it holds it cannot give, and a log with a step missing is no log a KV cache past that step can be made
	// again from. The storage is taken as emptied, whole, and the process starts again as a node wiped comes back
	// (spec/2-decisions/whole: Unreadable)
	case Stored::What::log_read:
		if (!(of_header(in.log) ? headers.read_done(in.value, in.ok, in.data) : logs.read_done(in.log, in.value, in.ok))) {
			net.log(std::format("node {}: its storage could not read {} of a log it holds: to be emptied, and the process started again", id, in.value.str()));
			store.restart_emptied();
		}
		// (read for a step of the lane's, or for another node while the lane's step takes it too: the lane has it as one
		// that came of another)
		if (in.ok && lane_.head() && lane_.run->id.request == in.value.request && lane_.of_log(in.value) && !lane_.held(in.value))
			lane_.put(in.value, std::vector<char>(in.data));
		logs_exchange.read_done(in.value, in.ok, std::move(in.data), now);
		settle();
		break;
	}
}

void Node::message(int from, std::vector<char> &&bytes)
{
	// a piece of a value, alone in its datagram, of a node or of a requester (the request itself, a token): it tells
	// nothing of its sender, which is not heard by it, and the node settles for it only as take says
	if (Piece p; decode_piece(bytes, group, p)) {
		if (from == id || !(layout.is_node(from) || layout.is_requester(from)) || !graph.of_layout(p.name))
			return;
		counts_.datagrams_in++;
		if (take(p, from, peers.ev.life_heard(from)))	// (no stamp in it: the life it was heard in last)
			settle();
		return;
	}
	Datagram d;
	if (!decode(bytes, group, d))
		return;
	// a name that is none of the layout's values no node of the group says, nor a shard that is none of the layout's: the
	// datagram is not one of its. (So what is kept of each node, an entry of the roster with a bit a shard, is no more
	// than the layout's shards take: Roster::held_most)
	if (std::any_of(d.asks.begin(), d.asks.end(), [&](const Ask &a) { return !graph.of_layout(a.name); }) ||
	    std::any_of(d.answers.begin(), d.answers.end(), [&](const Answer &s) { return !graph.of_layout(s.name); }) || !of_layout(layout, d.self.shard, d.self.storage) ||
	    std::any_of(d.entries.begin(), d.entries.end(), [&](const Listing &e) { return !of_layout(layout, e.shard, e.storage, e.left); }))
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
		sender.send(from, sender.head(from, datagram_bytes));
}

void Node::tick()
{
	// a poll period's work: what walks the nodes heard (a node's work for a datagram or a tick is the same at any number of
	// nodes)
	if (now - period_at >= times.poll) {
		period_at = now;
		up.forget(now, peers.ev.timeout);
		peers.period(now);
	}
	if (news_ < 0 || now - news_at_ >= times.poll) {
		news_ = headers.news();
		news_at_ = now;
	}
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
	drop_kv_cache();
	res.shard = to;
	left_on = mates.said;
	mates = {};
}

// The next node of its turn through all the others is met (Peers::meet): the two rosters are made the same by what goes
// between them, and each is told how long ago the other knew each node alive
void Node::meet(bool period)
{
	if (const int32_t x = peers.meet(now, period); x >= 0) {
		Datagram d = sender.head(x, datagram_bytes);
		d.asking = d.meeting = true;
		peers.met_by(sender.send(x, std::move(d)));
	}
}

void Node::tell_ago(int32_t x)
{
	for (size_t from = 0; from < (size_t)layout.N; from += ago_most) {
		Datagram d = sender.head(x, header_most);
		d.ago_from = (uint16_t)from;
		d.ago = peers.ev.ago((int32_t)from, id, now);
		sender.send(x, std::move(d));
	}
}

// ---- what it hears

bool Node::hear(Datagram &&d)
{
	const bool node = layout.is_node(d.from);
	if (d.from == id || (!node && !layout.is_requester(d.from)))
		return false;
	// what it says of the requests, before what else it says is taken: what the lane computes may be other by it. (A
	// requester speaks of its own alone)
	if (!node)
		std::erase_if(d.requests, [&](const RequestSaid &s) { return s.request.requester != d.from; });
	heard_node_ = heard_node_ || node;
	headers.hear(d.from, d.requests, d.next);
	choose(node ? d.from : -1);	// (it is there, though what it says of itself is taken after)
	// what it says of itself and of its lane, and what it tells of the roster (Peers::hear)
	const auto computes = [&] {
		const auto e = peers.ev.seen.find(d.from);
		return node && e != peers.ev.seen.end() ? e->second.said.request : RequestId{};
	};
	const RequestId computed = computes();
	bool back = false;
	peers.hear(d, now, back);
	if (computed && computes() != computed) {	// it goes on with another: the asks it left here for that one's steps go
		const Giving g = giving();
		owners([&](Owner &o) { g.let_go(o, d.from, computed); });
	}
	for (const RequestSaid &s : d.requests)
		logs_exchange.heard(d.from, s);
	// another keeps an entry of this node of a life not earlier than its own: its storage was wiped, as by such an echo
	// (message)
	if (const std::optional<Life> &other = peers.roster.other_life(); other && peers.ev.outlived(*other))
		store.incarnation_put(peers.ev.life.incarnation);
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
	// ... and of the asks this node said were as before (AsBefore): that they are, by the digest this node said last.
	// Each of them is kept still, by its word now
	if (d.as_before_answer)
		if (const auto said = as_before_waits_.find(d.from);
		    said != as_before_waits_.end() && d.as_before_answer->same && d.as_before_answer->digest == said->second) {
			as_before_waits_.erase(said);
			owners([&](Owner &o) { o.in.kept_still(d.from, d.stamp.life, d.echo.t); });
		}
	if (d.asking || !d.asks.empty())
		answer(d);
	if (node && peers.met_answers(d))
		tell_ago(d.from);
	return back;
}

void Node::ask_about_itself(int32_t x)
{
	if (x == id || (!layout.is_node(x) && !peers.ev.heard_of(x)))	// (a requester's address comes with what it sends)
		return;
	Datagram d = sender.head(x, datagram_bytes);
	d.asking = true;
	sender.send(x, std::move(d));
}

// ---- what it says

Self Node::make_self() const
{
	Self s;
	s.shard = res.shard;
	s.loaded = shard_loaded();
	s.storage = peers.roster.mine().storage;
	return s;
}

// The requests it speaks of to x, each once, as its storage has them (Headers::said). One in its turn: the one that is
// new, a poll period long; else, to each node, the next after the one it spoke of to it last, which goes round them all.
// The one it computes. And the one x computes: if it is this one too, or x computes none, the one x spoke of in its turn
// last. So who speaks of a request hears what became of it, whoever that is; and what a node says takes no more bytes for
// more requesters. To a requester, of its own
void Node::speak_of(int32_t to, Datagram &d)
{
	const auto say = [&](int32_t requester) {
		if (requester < 0 || std::any_of(d.requests.begin(), d.requests.end(), [&](const RequestSaid &s) { return s.request.requester == requester; }))
			return false;
		d.requests.push_back(headers.said(requester));
		return true;
	};
	if (!layout.is_node(to)) {
		say(to);
		d.next = heard_node_ ? headers.next() : 0;
		return;
	}
	d.next = headers.next();
	const int32_t mine = lane_.request.requester;	// (-1: it computes none)
	const auto of = peers.ev.seen.find(to);
	int32_t turn = news_;
	if (turn < 0 || turn == mine) {
		const int32_t last = of != peers.ev.seen.end() ? of->second.spoke : -1;
		turn = headers.after(last);
		if (turn == mine)
			turn = headers.after(turn);
		if (of != peers.ev.seen.end())
			of->second.spoke = turn;
	}
	say(turn);
	say(mine);
	if (of != peers.ev.seen.end() && !say(of->second.said.request.requester))
		say(of->second.turn);
}

// ---- what it lacks and takes of others, and what others ask of it (protocol/exchange/)

// What it lacks is asked for, owner by owner; the asks to a node go together (Asking)
void Node::ask()
{
	// the nodes of which what is heard is other than when it last settled: as they said, or by time alone
	const std::vector<int32_t> heard = peers.take_changed(now);
	if (verify && peers.ev.hears(now))
		for (int32_t x = 0; x < layout.N; x++)
			if (x != id && graph.is_gone(x) != peers.ev.gone(x, now)) {
				net.log(std::format("node {}: whether node {} is there is other in its graph than as it is heard", id, x));
				std::abort();
			}
	const Sources src = sources();
	Asking asking(src, sender, as_before_waits_);
	const auto ask_of = [&](Owner &o) {
		if (!o.asks())
			return;
		o.say_wants(src, heard);
		asking.ask(o, heard);
	};
	weights.first = mates.first_copy();
	weights.pressed = false;
	if (weights.one_more_copy())
		request_owners([&](Owner &o) { weights.pressed = weights.pressed || o.in.asks_as(Class::bulk); });
	ask_of(weights);
	request_owners(ask_of);
	logs_exchange.lane = exchange_ ? &exchange_->in : nullptr;
	ask_of(logs_exchange);
	asking.send();
}

// A piece goes to who lacks its value, by its name: each owner that takes it (Owner::takes); one of a request the
// lane is not on goes nowhere. Whether there is anything to settle for (take_piece)
bool Node::take(const Piece &p, int32_t from, const Life &life)
{
	counts_.pieces_in++;
	bool taken = false, settles = false;
	owners([&](Owner &o) {
		if (o.takes(p.name) && take_piece(o, p, from, life, now, switches.last_window_once, graph, peers.ev.link(from), settles))
			taken = true;
	});
	counts_.pieces_unused += !taken;
	return settles;
}

// Each ask goes to the owner its name is asked of (asked_of), which answers it (Giving::answer); the asker is answered
// at once that it was heard (what it is given waits for the link up), and of each value it asked for, how it is here
// (Answer): held, behind so much; being read; not held (what is asked of no owner here: not held). The asks it left
// here said to be as before (AsBefore), all at once: they are, if the owners keep as many for it as it says, of that
// digest, before this datagram's asks are taken; then each is as if said again by name (Giving::as_before). They
// are not: none is, and the asker says them one by one
void Node::answer(const Datagram &d)
{
	const Giving g = giving();
	std::optional<AsBefore::Answer> as_before;
	if (d.as_before) {
		AsBefore kept;
		owners([&](const Owner &o) {
			const AsBefore of = o.out.as_before(d.from);
			kept.count += of.count;
			kept.digest ^= of.digest;
		});
		as_before = AsBefore::Answer{ kept == *d.as_before, d.as_before->digest };
		if (as_before->same)
			owners([&](Owner &o) { g.as_before(o, d.from); });
	}
	std::vector<Answer> said;	// of each value once: its asks, one a run of pieces missing, come one after another
	for (const Ask &a : d.asks) {
		Answer s{ a.name };
		if (Owner *o = asked_of(a.name, a.of))
			s = g.answer(*o, a, d.from);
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
		const size_t room = (said.empty() ? 0 : 1 + answer_bytes * said.size()) + (as_before ? as_before_answer_bytes : 0);	// (fewer than the bytes the asks took)
		Datagram back = sender.head(d.from, datagram_bytes - room);
		back.as_before_answer = as_before;
		while (!said.empty() && header_size(back) + 1 + answer_bytes * said.size() > datagram_bytes)	// (what it says of itself is larger than that)
			said.pop_back();
		back.answers = std::move(said);
		sender.send(d.from, std::move(back));
	}
}

// The owner a name is asked of: of no request, the process's weights, if they are what a storage holds. Of a request:
// the lane, if it runs it and holds it in memory; else its logs and headers, if one holds it (written or being written; a
// slice: the whole it is cut of), whatever the lane runs; else the lane, if it runs it. What is of a request not in the
// lane and in no log and no header it does not have, and will not
Owner *Node::asked_of(const Name &n, Class of_class)
{
	if (!n.request)
		return in_storage(n) ? &weights : nullptr;
	RunExchange *of = exchange_ && lane_.request == n.request ? &*exchange_ : nullptr;
	if ((!of || !of->to_give(n, of_class)) && (logs_exchange.holds(n) || logs_exchange.stores(n)))
		return &logs_exchange;
	return of;
}

// who waited for what an owner makes no more is told so, by what the node says of itself: its record says what it
// holds instead
void Node::tell_no_more(const std::set<int32_t> &askers)
{
	for (int32_t x : askers)
		sender.send(x, sender.head(x, datagram_bytes));
}

// What waits for its link up leaves (Uplink::drain): but what is for a node that is gone, not known alive for a timeout
// (a requester: asked and silent that long). Each piece goes alone in its datagram (encode_piece)
void Node::drain()
{
	up.drain(
		now, [&](int32_t to) { return layout.is_node(to) ? peers.ev.gone(to, now) : peers.ev.absent(to, now); },
		[&](int32_t to, const Piece &piece) { sender.send_piece(to, piece); });
	// what left makes room for what is next to be read for others
	logs_exchange.read(now);
	weights.read(now);
}

// ---- what it does now

void Node::settle()
{
	while (next()) {
	}
	if (lane_.run) {
		lane_.note_stopped(now);
		retain();
		exchange_->make();
	}
	list_itself();
	self_ = make_self();
	lane_.rec = lane_.record();
	const Giving g = giving();
	if (exchange_)
		tell_no_more(g.kept(*exchange_, exchange_->take_held_changed()));
	tell_no_more(g.kept(weights, weights.reads.take_came()));
	tell_no_more(g.kept(logs_exchange, logs_exchange.reads.take_came()));
	ask();
	drain();
}

// Its entry in the roster: where it is, what its storage holds, and the shards it is to be asked for what is made there
// though it is on them no more. Those of the stages it has a log of, by the logs its storage holds, a process started
// again having them as the one before: each shard whose parts of the handoff one has, and of one with none (the last
// stage's, or one filled alone) the stage's first, for the stage is what is asked for what its nodes log alike. Those it
// held values of last first: an entry says no more than a few (Listing::left). It is as it was while what it follows from
// is (Listed)
void Node::list_itself()
{
	const Listed by{ peers.ev.life, res.shard, res.stored_changes, logs.changes() };
	const bool same = listed_ == by;
	if (same && !verify)
		return;
	std::vector<int32_t> holds;
	const auto of_its_own = [&](int g) { return layout.stage(layout.home(id)) == g || (res.shard >= 0 && layout.stage(res.shard) == g); };
	for (const Log *l : logs.latest()) {
		const std::vector<int32_t> made = l->shards();
		holds.insert(holds.end(), made.begin(), made.end());
		if (made.empty() && !l->empty() && !of_its_own(l->id().stage))
			holds.push_back(layout.shard(l->id().stage, 0));
	}
	if (peers.roster.own(peers.ev.life, res.shard, res.said(), holds) && same) {
		net.log(std::format("node {}: its entry in the roster was to be other", id));
		std::abort();
	}
	listed_ = by;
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
	// What its storage is to hold and does not (Residence::pull), whatever its node does: the storage is the device's
	if (res.pull())
		return true;
	if (res.loaded != res.shard)		// a step is computed on a shard, with its weights loaded
		return false;
	if (!lane_.head())
		return false;
	std::optional<Name> rows;	// its next step's, lacked
	if (lane_.next(rows))
		return true;
	// its rows, which its own storage holds though its weights were loaded with no tables there: read as for
	// any node that asks them (make_for), no node asked
	if (rows && exchange_->makes_on_demand(*rows) && !exchange_->out.jobs.count(*rows)) {
		giving().make_for(*exchange_, *rows, id, Class::step);
		return true;
	}
	return false;
}

// The request the lane computes is the first of those to compute, whatever it is at: another before it is taken up at
// once, and it waits in the queue, its logs kept. With none to compute, the one it has stays until it is over: it lacks
// tokens that a node there has. When its run ends or one begins, what the node asks and gives of the run goes with it, and
// is made with it
bool Node::choose(int32_t heard)
{
	std::optional<RequestId> r = headers.first([&](int32_t x) { return x == heard || !peers.ev.gone(x, now); });
	if (!r && headers.unfinished(lane_.request))
		r = lane_.request;
	if (!lane_.tell(r))
		return false;
	if (r)
		net.log(std::format("node {}: computes request {}", id, r->str()));
	if (exchange_)
		giving().over(*exchange_);
	if (lane_.run)
		exchange_.emplace(lane_, peers, self_);	// (in place of the one of the run before)
	else
		exchange_.reset();
	return true;
}

void Node::drop_kv_cache()
{
	if (lane_.run)
		lane_.drop_kv_cache();
}

// Retains, of the lane's run (Lane::retain: its values); and what it made for others, once no one asks
void Node::retain()
{
	lane_.retain(exchange_->outside(here()));
	giving().expire(exchange_->out, lane_.run->values);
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
// lane does: what a KV cache let go of had made is in the logs
bool Node::spare() const
{
	return mates.said >= 0;
}

// ---- its lane

bool Node::stands(const Ticket &t, Of of) const
{
	if (t.load_epoch != res.epoch || !runs(t.run))
		return false;
	const KvCache &kv = lane_.run->kv;
	return of == Of::run || (t.kv_cache == kv.version && (of == Of::kv_cache || (kv.step && kv.step->i == t.step)));
}

// ---- what is read of it

uint64_t Node::held_bytes() const
{
	uint64_t b = headers.held_bytes();
	owners([&](const Owner &o) { b += o.held_bytes(); });
	// ... and what its storage has not written yet, the bytes of which the lane's memory shares no more
	for (const auto &[id, log] : logs.all())
		for (const auto &[n, bytes] : log.putting())
			if (!lane_.run || !lane_.run->values.held(n))
				b += bytes;
	return b;
}

Node::HeldMost Node::held_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b)
{
	const uint64_t askers = 2 * (uint64_t)layout.P + 1;
	HeldMost h;
	h.values = request_values_most(layout, t, tokens, b);
	h.serving = Give::made_most(layout, tokens, b) + askers * Uplink::outbox_most(times, t.link, Give::names_asked) + WeightsExchange::read_most(t) +
		    LogsExchange::read_most(t);
	const size_t stored = Give::stored_most(t, times);	// (of the weights, of the logs, and of the lane)
	h.tables = Peers::held_most(layout, t) + Graph::held_most(layout) + Far::held_most(layout.N) + 2 * Give::awaited_most({ stored, 0 }) +
		   Give::awaited_most({ stored, Give::to_make_most(layout, t) }) + Uplink::gave_most(times, t.link) + Headers::held_most(t.n_ctx, t.requesters_heard);
	h.pulled = Residence::held_most(t);
	return h;
}

std::string Node::waits() const
{
	std::string s = std::format("node {}: shard {}{}", id, res.shard, res.loaded == res.shard ? "" : " (not loaded)");
	s += weights.waits(now);
	if (exchange_)
		s += exchange_->waits(now);
	return s;
}

}	// namespace protocol
