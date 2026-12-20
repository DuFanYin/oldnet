// How the pulling of what a request waits for goes at this node (AskedPeers, asked_peers.cpp; docs/protocol.md, "Pulling
// a missing value"): delivery's. A request's things, as all of them are (request_delivery.h): each reads only what its
// methods are given, and sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>

#include "protocol/node/base/node_clock.h"
#include "protocol/node/delivery/receiving.h"
#include "protocol/settings.h"

namespace protocol {

// The nodes the wait has asked, and how far the asking went (AskedPeers): by node, how its answers to this node's pulls
// go, when one is waited for and how long the last took; of the wait (ValueWait), whether it was asked about since all
// of it was known to be made, whether everyone who can have it was asked, and when the answers last changed. When to
// ask a node again is read here (ask_due), and when the answers have settled for a lost value (answers_settled). It goes
// with what the wait is for (wait_changed).
class AskedPeers {
public:
	// a node asked (pull) in this wait: when its last answer came (0: none to this wait's questions yet), how many
	// questions in a row it has not answered, and whether it was asked before what the wait is for came to be known
	// made (asked again once it has answered)
	struct Peer {
		uint64_t answered = 0;
		int unanswered = 0;
		bool again = false;
	};

	// x was pulled from, by name or by piece, and has not answered yet
	bool pulled(int x) const { return pulled_at.count(x) > 0; }
	bool none_pulled() const { return pulled_at.empty(); }
	// how many of the wait's questions in a row x has not answered
	int unanswered(int x) const
	{
		auto a = asked.find(x);
		return a != asked.end() ? a->second.unanswered : 0;
	}
	// how long x's answer to a pull from this node takes: as long as its last took; before one came, a round trip at
	// the latest (twice Settings::trip_ms)
	uint64_t answer_time(int x, const Settings &set) const
	{
		auto it = answered_in.find(x);
		return it != answered_in.end() ? it->second : 2 * ms_ns(set.trip_ms);
	}
	// Node x was pulled from and its answer has not come in the time it takes: missing_timeout_ms and as long as its
	// answer takes (answer_time), twice that for each pull in a row it did not answer (it may have failed, or not know
	// the request), a poll period at most
	bool overdue(int x, const NodeClock &clock, const Settings &set) const;
	// Node x is silent: two of its answers in a row are missing (asked again and that answer overdue too, or asked once
	// more since without one). One answer missing is as likely a datagram lost as a failed node or cut off; two in a row, a
	// node that does not answer. Not only while the last is overdue: a node is asked again as soon as it is (ask_due), and
	// the nodes asked first would be silent together only when their answers fell due in one tick
	bool silent(int x, const NodeClock &clock, const Settings &set) const
	{
		const int k = unanswered(x);
		return k >= 2 || (k == 1 && overdue(x, clock, set));
	}
	// Node x is asked now, by its answers: one never asked in this wait, at once; one asked, once its answer is
	// overdue; one that answered, at once if it was asked before what is waited for came to be known made, else a poll
	// period after it (a maker in flight tells when it has made the value: promise)
	bool ask_due(int x, const NodeClock &clock, const Settings &set) const;

	// x is asked about what the wait is for (PullMode::ask, PullMode::say) now: one more unanswered if it was waited for
	void asked_now(int x, uint64_t now);
	// x is pulled from by piece now
	void pulled_now(int x, uint64_t now) { pulled_at[x] = now; }
	// x answered a pull (rec_no), now
	void answered(int x, uint64_t now);
	// what x was asked for came from it, now: its answer, if it was pulled from (as long as it took)
	void answered_by_value(int x, uint64_t now);
	// everything the wait is for came to be known made: each node asked is asked again once it has answered
	void all_known_made()
	{
		for (auto &[x, a] : asked)
			a.again = true;
	}
	// the wait was asked about since all of it was known to be made (PullTiming::all_made)
	bool asked_made() const { return asked_made_; }
	// a node that makes a value it waits for said it will not: everyone who can have it is pulled from
	bool wide() const { return wide_; }
	// everyone who can have what it waits for has been asked, and has had the time to answer (`wait`): since it was
	// asked of everyone, and since the answers last changed (a node not heard for a while, as after a cut, counts as
	// gone until it answers: the first answers back must not end the wait for it)
	bool answers_settled(const NodeClock &clock, uint64_t wait) const
	{
		return t_wide && clock.reached(std::max(t_wide, t_no) + wait);
	}
	// Value grp (an all-reduce's partial sums: their ValueRoles::group) was asked for from a node (PullMode::ask) that has
	// not answered and is not overdue, and that answered the question before (one that missed it is no evidence of an
	// answer coming): what it gives is waited for
	bool asked_for(const ValueName &grp, const NodeClock &clock, const Settings &set, const Receiving &receiving) const;

	// it is asked about once all of it is known to be made
	void asked_as_made() { asked_made_ = true; }
	// it was asked of everyone, now if not before
	void asked_wide(uint64_t now)
	{
		if (wide_ && !t_wide)
			t_wide = now;
	}
	// the answers about what the wait is for changed, now (ValueAnswers::answer)
	void answers_changed(uint64_t now) { t_no = now; }
	// none of the nodes asked first gives hope: everyone who can have what it waits for is asked
	void widen() { wide_ = true; }
	// what the wait is for changed: the nodes asked are as not asked, nobody asked of it yet; how long each took to
	// answer stays (a node pulled from is waited for that long more)
	void wait_changed()
	{
		asked.clear();
		pulled_at.clear();
		asked_made_ = false;
		t_no = 0;
		wide_ = false;
		t_wide = 0;
	}

private:
	std::map<int, Peer> asked;
	std::map<int, uint64_t> pulled_at;	// by node: when this node last pulled from it, not answered yet
	std::map<int, uint64_t> answered_in;	// by node: how long its last answer to a pull took (a record, or the
						// first piece of a value pulled from it), kept from one wait to the next
	bool asked_made_ = false;
	uint64_t t_no = 0;		// when the answers last changed: a lost value waits for them to settle
	bool wide_ = false;
	uint64_t t_wide = 0;
};

}	// namespace protocol
