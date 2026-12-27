// The asking side of a node. At each settle it sets what each holding wants (wants) and asks each wanted value that is
// due of one node (whom), the asks to one node together in its datagrams; an arriving piece is put where it is missing,
// and a value, once whole, where its name says. Its state: what is asked and what is arriving.
#pragma once
#include <cstdint>
#include <functional>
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
#include "protocol/exchange/holdings.h"
#include "protocol/exchange/of_run.h"
#include "protocol/exchange/wants.h"
#include "protocol/exchange/whom.h"
#include "protocol/io/storage.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/jobs.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// Cached: the names each need is asked by (Asker::say_wants), kept from one settle to the next. The names themselves
// are in the run's Fetch, one group per need (Fetch::groups). Which needs there are depends on the lane's own state and
// the node's (the key: WantsBy): when it changes they are laid out again. What a need is asked by depends also on which
// values are held and which are arriving: an all-reduce is repaired value by value (Reduce); any other need, one name
// or a few, is recomputed when one of the values it reads changes.
struct Wanted {
	struct Routed {
		Need need;
		std::optional<Reduce> reduce;	// round: the all-reduce
	};
	std::vector<Routed> needs;
};

class Asker {
public:
	// How a datagram of its asks leaves; the node provides both. head: the header every datagram to an endpoint
	// begins with, within `most` bytes. send: sends it.
	struct Voice {
		std::function<Datagram(int32_t to, size_t most)> head;
		std::function<void(int32_t to, Datagram &&d)> send;
	};
	Asker(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, const Placement &placement, const Hearsay &hearsay, Voice voice,
	      Residence &res, NodeStorage &store, Headers &headers, Lane &lane, Changes &changes)
		: env_(env), switches_(switches), verify_(verify), ev_(ev), placement_(placement), hearsay_(hearsay), voice_(std::move(voice)), res_(res), store_(store),
		  headers_(headers), lane_(lane), changes_(changes)
	{
	}
	// The lane's run was replaced, or ended: what is kept of the old run's asks is dropped, and created for a new
	// one. jobs: what the run makes for askers (nullptr: there is no run).
	void run_changed(const Jobs *jobs);
	// Asks for what it lacks: for the weights, then for the lane's run, then for the headers; the asks to one node
	// go together. since: what changed since it last asked, as the node took it from its change list. first_copy:
	// the first copy of its shard's weights is this node's to pull (Mates::first_copy).
	void ask(const Changes &since, bool first_copy, uint64_t now);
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
		c += weights_in_.copies;
		c += headers_in_.copies;
		if (run_)
			c += run_->in.copies;
		return c;
	}
	// the bytes of what comes in pieces
	uint64_t held_bytes() const { return weights_in_.held_bytes() + (run_ ? run_->in.held_bytes() : 0); }
	// one line: what a holding asks and of whom (empty: nothing)
	std::string waits(Holding h, uint64_t now) const;
	// Sets in the run's Fetch what the run wants, only where it changed. anew: the needs, when which needs there
	// are may have changed (nullptr: they are as they were laid out); they are taken. request_said:
	// OfRun::request_said. held, coming: the names whose being held changed, and those whose pieces started or
	// stopped arriving, since the last call. It reads nothing of the asking side but its arguments.
	static void say_wants(const Lane &lane, const Jobs &jobs, int32_t request_said, std::vector<Need> *anew, Fetch &f, Wanted &w, const std::vector<Name> &held,
			      const std::vector<Name> &coming);
	// Which of several like nodes w is asked of: the asker's place; and for values asked several at once of the
	// same nodes (one per step, or the ranges of one whole), the step or range number on from it.
	static uint32_t turn_of(const Want &w, uint32_t place) { return w.peer || in_storage(w.name) ? place + (uint32_t)w.name.step : place; }

private:
	const Env &env_;
	const Switches &switches_;
	const Verifier &verify_;
	const Evidence &ev_;
	const Placement &placement_;
	const Hearsay &hearsay_;
	const Voice voice_;
	Residence &res_;	// a range that came whole is put there (Residence::put)
	NodeStorage &store_;
	Headers &headers_;	// the request itself or a token that came is put there (Headers::put)
	// a value of the run that came is put there, and its log's first cell moved forward (Lane::put, Lane::fill_on)
	Lane &lane_;
	// the node's change list: the run's Fetch records the names whose pieces start or stop arriving
	Changes &changes_;
	const Jobs *jobs_ = nullptr;	// what the run makes for askers (while there is a run)

	// ---- what it keeps
	// what is asked and what is arriving: for the weights and the tables; for the headers
	Fetch weights_in_, headers_in_;
	WeightsWanted weights_wanted_;
	HeadersWanted headers_wanted_;
	// ... and for the lane's run, with the key its wants are laid out under and what is cached of the others' word
	// of its request
	struct OfLane {
		OfLane(const Layout &l, std::vector<Name> *coming) : in(coming), of(l) {}
		Fetch in;
		Wanted wanted;
		OnChange<WantsBy> by;
		OfRun of;
	};
	std::optional<OfLane> run_;
	Fetch::Copies copies_before_;	// of the runs before this one
	// The nodes that give it what takes a slot of its link down, of all its holdings; they outlive the run and the
	// node's place: what was asked may still come.
	Slots slots_{ env_.terms.link.givers_at_once() };
	// the nodes it told that its asks are as before (as_before) and that have not confirmed since, each with the
	// digest sent
	std::map<int32_t, uint32_t> as_before_waits_;

	Fetch *in(Holding h) { return h == Holding::weights ? &weights_in_ : h == Holding::logs ? &headers_in_ : run_ ? &run_->in : nullptr; }
	// The asks of one settle. out: the datagrams, by node asked. said_again: the nodes whose kept asks were said
	// again, their poll period over. said_anew: the nodes to which such an ask says something new. asks: what each
	// holding asks for now.
	struct Settling {
		std::vector<const Fetch *> asks;
		std::map<int32_t, Datagram> out;
		std::set<int32_t> said_again, said_anew;
	};
	void run_wants(const Changes &since, uint64_t now);	// sets in its Fetch what the run wants
	// The farthest step known to be made on a stage (OfRun::Made): as the nodes said, or that of the last token
	// made
	int32_t made_to(int stage) const;
	// Asks each value of `f` that is wanted and due of one node. request, of_run: for the run's values, the lane's
	// request and what is cached of the others' word of it (nullptr: values of no request). stopped_at: since when
	// no step of the run runs (0: one runs, or no request). heard: the nodes whose evidence changed since it last
	// asked.
	void ask_for(Settling &s, Fetch &f, const RequestId *request, const OfRun *of_run, uint64_t stopped_at, const std::vector<int32_t> &heard, uint64_t now);
	Datagram &datagram(Settling &s, int32_t x);
	void as_before(Settling &s, int32_t x);
	void send(Settling &s);	// sends what was not sent as it was asked
	bool take_piece(Holding h, Fetch &f, const Piece &p, int32_t from, const Life &life, uint64_t now, bool &settles);
	// a value came whole: it is put where its name says
	void put(Holding h, const Name &n, std::vector<char> &&bytes);
};

}	// namespace protocol
