// The asking side of a node. At each settle it sets what each holding wants (wants) and says of which node each wanted
// value that is due is asked (whom); the node sends it. An arriving piece is put where it is missing, and a value, once
// whole, where its name says. Its state: what is asked and what is arriving.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/hearsay.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/holdings.h"
#include "protocol/exchange/wants.h"
#include "protocol/exchange/whom.h"
#include "protocol/io/storage.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/jobs.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// Cached: what each endpoint said last of a request that a header lacks something of: it is asked for that, while it
// answers. Updated each time one speaks: the one asked may be gone while another says what it said.
class HeadersWanted {
public:
	void heard(const Headers &headers, int32_t x, const RequestSaid &s)
	{
		if (headers.lacks(s))
			more_[s.request.requester] = HasMore{ x, s };
	}
	void kept_up(const Headers &headers)	// entries for what a header lacks no more are dropped
	{
		std::erase_if(more_, [&](const auto &m) { return !headers.lacks(m.second.said); });
	}
	const std::map<int32_t, HasMore> &more() const { return more_; }	// by requester: who has what its header lacks

private:
	std::map<int32_t, HasMore> more_;
};

// Used only where asks are kept: the farthest step known to be made on each stage, by what a node of it, or of a later
// stage, has said its KV cache includes, over all that nodes said while the run lasts (each stage made every step through
// it). What was made stays made, however long ago it was said and whatever became of that node since.
struct Made {
	explicit Made(const Layout &l) : said((size_t)l.G, EMPTY) {}
	std::vector<int32_t> said;	// by stage
	void says(const Layout &l, int32_t shard, int32_t step)	// a node on this shard has made this step
	{
		for (int g = shard < 0 ? -1 : l.stage(shard); g >= 0 && said[(size_t)g] < step; g--)
			said[(size_t)g] = step;
	}
	void hear(const Layout &l, const Holders &holders, const std::vector<int32_t> &of)	// what these say now
	{
		for (int32_t x : of)
			if (const Entry *e = holders.said(x))
				says(l, e->self.shard, e->said.rec.cache);
	}
	// ... or the step of the last token made, which every stage made (token; EMPTY: none but the prompt's, had from
	// the start, which say nothing)
	int32_t to(int stage, int32_t token) const { return stage < 0 ? EMPTY : std::max(said[(size_t)stage], token); }
};

// What a node is to say of what it lacks, in this order.
struct Asks {
	struct Saying {
		int32_t to = -1;
		std::optional<Ask> ask;	// none: a datagram alone, to hear of it
	};
	std::vector<Saying> all;
	// By node: its asks of these names were said before, and one word says that they are as before (AsBefore) in
	// place of those not sent yet.
	struct Same {
		AsBefore word;
		std::set<Name> names;
	};
	std::map<int32_t, Same> as_before;
	void say(int32_t to, const Ask &a) { all.push_back(Saying{ to, a }); }
	void touch(int32_t to) { all.push_back(Saying{ to, std::nullopt }); }
};

// What is to be said goes in datagrams, to each node in the order it is said. head(to): a datagram to that node, begun
// with what the node says of itself; send(to, datagram): it leaves. One that the next ask no longer fits in leaves at once
// and another is begun; the last to each node leaves at the end, the nodes in their order. The word that a node's asks
// are as before goes in the last datagram to it, in place of the asks of those names there; not of one that asks for what
// is ready alone, or says a loss: those say something new.
template <class Head, class Send> void say_in_datagrams(Asks &&asks, Head head, Send send)
{
	std::map<int32_t, Datagram> out;
	for (const Asks::Saying &s : asks.all) {
		const auto [it, first] = out.try_emplace(s.to);
		Datagram &d = it->second;
		if (first || header_size(d) + ask_bytes > datagram_bytes) {
			if (!first)
				send(s.to, std::move(d));
			d = head(s.to);
			d.asking = true;
		}
		if (s.ask)
			d.asks.push_back(*s.ask);
	}
	for (const auto &[x, same] : asks.as_before) {
		Datagram &d = out.at(x);
		std::erase_if(d.asks, [&](const Ask &a) { return !a.ready && !a.lost && same.names.count(a.name) > 0; });
		d.as_before = same.word;
	}
	for (auto &[x, d] : out)
		send(x, std::move(d));
}

// A piece of n that came is this holding's to take, if it asked for it: the weights', of no request; the headers', the
// request itself or a token its storage's headers hold not; the run's, of the lane's request, held neither by the run
// nor by its header
bool takes(Holding h, const Name &n, const Lane &lane, const Headers &headers);

class Asker {
public:
	Asker(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, const Placement &placement, const Hearsay &hearsay,
	      Residence &res, NodeStorage &store, Headers &headers, Lane &lane, Changes &changes)
		: env_(env), switches_(switches), verify_(verify), ev_(ev), placement_(placement), hearsay_(hearsay), res_(res), store_(store),
		  headers_(headers), lane_(lane), changes_(changes), holders_(env, verify, ev, placement, res)
	{
	}
	// The lane's run was replaced, or ended: what is kept of the old run's asks is dropped, and created for a new
	// one. jobs: what the run makes for askers (nullptr: there is no run).
	void run_changed(const Jobs *jobs);
	// Asks for what it lacks: for the weights, then for the lane's run, then for the headers. since: what changed
	// since it last asked, as the node took it from its change list. first_copy: the first copy of its shard's
	// weights is this node's to pull (Mates::first_copy).
	Asks ask(const Changes &since, bool first_copy, uint64_t now);
	// A piece of a value arrived from node `from`, in that life of its: it goes to each holding that takes its name
	// (takes) and asked for it. taken: by at least one. settles: the node should settle now: the value is whole, or
	// half of the window asked has arrived and more is to be asked (otherwise one more piece of an incomplete value
	// changes nothing the node decides by).
	struct Took {
		bool taken = false, settles = false;
	};
	Took take(const Piece &p, int32_t from, const Life &life, uint64_t now);
	// endpoint x says this of a request: what its header lacks may be had of it
	void heard(int32_t x, const RequestSaid &s) { headers_wanted_.heard(headers_, x, s); }
	// What d's sender says of the values asked of it, each passed to the holding that takes its name. And of the
	// asks said to be as before (AsBefore): if it confirms the digest last sent, each of them is still kept, by its
	// word now.
	void answered(const Datagram &d);
	int slots_taken(uint64_t now) const { return slots_.taken(now); }	// (Slots::taken)
	// what asking of one node after another cost, of all it asked for (Fetch::Copies)
	Fetch::Copies copies() const
	{
		Fetch::Copies c = copies_before_;
		c += weights_in_.copies();
		c += headers_in_.copies();
		if (run_)
			c += run_->in.copies();
		return c;
	}
	// the bytes of what comes in pieces
	uint64_t held_bytes() const { return weights_in_.held_bytes() + (run_ ? run_->in.held_bytes() : 0); }
	// one line: what a holding asks and of whom (empty: nothing)
	std::string waits(Holding h, uint64_t now) const;

private:
	const Env &env_;
	const Switches &switches_;
	const Verifier &verify_;
	const Evidence &ev_;
	const Placement &placement_;
	const Hearsay &hearsay_;
	Residence &res_;	// a range that came whole is put there (Residence::put)
	NodeStorage &store_;
	Headers &headers_;	// the request itself or a token that came is put there (Headers::put)
	// a value of the run that came is put there (Lane::put)
	Lane &lane_;
	// the node's change list: the run's Fetch records the names whose pieces start or stop arriving
	Changes &changes_;
	const Jobs *jobs_ = nullptr;	// what the run makes for askers (while there is a run)

	// ---- what it keeps
	Holders holders_;	// who has what it lacks, and who is to make it
	// The nodes that give it what takes a slot of its link down, of all its holdings; they outlive the run and the
	// node's place: what was asked may still come.
	Slots slots_{ env_.givers_at_once() };
	// what is asked and what is arriving: for the weights and the tables; for the headers
	Fetch weights_in_{ &slots_ }, headers_in_{ &slots_ };
	HeadersWanted headers_wanted_;
	// ... and for the lane's run, with the key its wants are laid out under
	struct OfLane {
		OfLane(const Layout &l, Slots *slots, std::vector<Name> *coming) : in(slots, coming), made(l) {}
		Fetch in;
		Wanted wanted;
		OnChange<WantsBy> by;
		Made made;
	};
	std::optional<OfLane> run_;
	Fetch::Copies copies_before_;	// of the runs before this one
	// the nodes it told that its asks are as before (as_before) and that have not confirmed since, each with the
	// digest sent
	std::map<int32_t, uint32_t> as_before_waits_;

	Fetch *in(Holding h) { return h == Holding::weights ? &weights_in_ : h == Holding::logs ? &headers_in_ : run_ ? &run_->in : nullptr; }
	const Fetch *in(Holding h) const { return const_cast<Asker *>(this)->in(h); }
	uint64_t again() const { return env_.times.ask_again(env_.terms.link); }	// how long after an ask a value is asked for again
	// The asks of one settle. said_again: the nodes whose kept asks were said again, their poll period over.
	// said_anew: the nodes to which such an ask says something new.
	struct Settling {
		Asks out;
		std::set<int32_t> said_again, said_anew;
	};
	void check_there(uint64_t now) const;	// to verify: which nodes are there is the same in the placement as they are heard
	// Sets in its Fetch what the run wants. weights_places: Ranges::places
	void run_wants(const Changes &since, int weights_places, uint64_t now);
	// The farthest step known to be made on a stage (Made): as the nodes said, or that of the last token
	// made
	int32_t made_to(int stage) const;
	// Of whom w is asked: one that gives it; else where asks are kept one that is to make it (not what takes a slot);
	// else the next by name: one of them may hold it and its record not say so. That it was asked by name is held
	// against no node: one that says since that it holds the value, or is to make it, is one of the former at once.
	Whom whom(const Want &w, const Asked &a, uint64_t now) const;
	// ... in the turn of a, w's ask: how far it came is kept there. A turn that is over begins again once an ask's time has
	// gone by since a node was last asked.
	Whom in_turn(const Want &w, Asked &a, uint64_t now) const;
	// Asks each value of `f` that is wanted and due of one node. heard: the nodes whose evidence changed since it
	// last asked.
	void ask_for(Settling &s, Fetch &f, const std::vector<int32_t> &heard, uint64_t now);
	// Asks for the value of a, which is due: of one that holds it each time, as long as that one goes on giving it; of one
	// that keeps the ask as the node to make it, only when there is something new to say, or once a poll period.
	void ask_one(Settling &s, Fetch &f, Asked &a, uint64_t now);
	bool waits_there(const Asked &a, uint64_t now) const;	// the node asked keeps the ask, and need not be told again
	// The value of a, its ask left with a node that does not hold it, holds this node up: it is looked for by name besides,
	// of who holds it now (ready: given if held, else nothing kept of the ask nor made for it). Of its counterpart and its
	// own shard's nodes, the likeliest, each poll period; of its other candidates one after another, on in its turn.
	void look_on(Settling &s, const Want &w, Asked &a, const Ask &ready, uint64_t now);
	// The asks left with x that x said it keeps were said again in this settle, their poll period over: in place of each of
	// them x is told that they are as before (AsBefore), if it may be.
	void as_before(Settling &s, int32_t x);
	// takes the piece for this holding, which asked for it
	Took take_piece(Holding h, const Piece &p, int32_t from, const Life &life, uint64_t now);
	// a value came whole: it is put where its name says
	void put(Holding h, const Name &n, std::vector<char> &&bytes);
};

}	// namespace protocol
