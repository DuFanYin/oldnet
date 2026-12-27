// Node 1 of a few nodes on two stages, and what it has heard of the others: for the tests of who holds a value, of
// whom it is asked and by which names it is wanted.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/evidence/peers.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/whom.h"
#include "protocol/serving/residence.h"

namespace peers_fixture {

using namespace protocol;

inline const Verifier verify_off{ false, {} }, verify_on{ true, {} };

inline constexpr uint64_t T = 4000, P = 1000;	// the timeout, the poll period

inline Life life_of(int32_t x) { return Life{ 1, (uint32_t)x + 5 }; }	// the life node x says all it says in

// Node x says to `peers`, in a datagram that echoes this node's stamp `echo`: it is on shard q, its KV cache of `request`
// after step `cache`, its log put through step `log_to`; and its storage holds the weights of shard `pulled` besides the
// layout's; and node `alive` was alive just before the stamp it echoes
inline void says(Peers &peers, const RequestId &request, int32_t log_to, int32_t x, int32_t q, int32_t cache, uint64_t echo, uint64_t now, int32_t pulled = -1,
		 int32_t alive = -1)
{
	Datagram d;
	d.from = x;
	if (alive >= 0) {
		d.ago_from = alive;
		d.ago = { 0 };
	}
	d.stamp = Stamp{ life_of(x), now };
	d.echo = Stamp{ peers.ev.life, echo };
	d.self.shard = q;
	d.self.loaded = true;
	if (pulled >= 0)
		d.self.storage.hold_besides(pulled);
	Section &s = d.section;
	s.request = request;
	s.rec.cache = cache;
	s.rec.log_to.shared = log_to;
	// its entry in the roster, as its node writes it of that: where it is, what its storage holds
	d.entries = { Listing{ x, d.stamp.life, (uint32_t)now, q, d.self.storage, {} } };
	peers.ev.own_echo(d);
	bool back = false;
	peers.hear(d, now, back);
}

// Two stages of one shard, two nodes each (or as many as are asked for, in turn on the one and the other): nodes 0 and 2
// on shard 0, 1 and 3 on shard 1. Node 1 is the one that asks: it lacks what stage 0 hands on of step 3
struct World {
	const Layout layout;
	Terms terms;
	const Switches switches;
	const Timing times{ 0, P, T };
	const Env env;
	std::vector<int32_t> changed;	// the nodes of which what is heard changed, until taken
	Peers peers;
	LaneRecord own;
	const RequestId request;	// the one its lane computes
	int32_t log_to = EMPTY;	// what a node says of its stage's log (says)
	explicit World(int N = 4, int P = 1) : layout(block_layout(2, P, N, 1)), terms(terms_of_layout()), env(1, layout, terms, times, 0), peers(env, changed), request{ N, 1 }
	{
		own.cache = 2;
	}
	Terms terms_of_layout() const
	{
		Terms t;
		t.model = ModelShape(layout.G);
		return t;
	}
	void says(int32_t x, int32_t q, int32_t cache, uint64_t echo, uint64_t now, int32_t pulled = -1, int32_t alive = -1)
	{
		peers_fixture::says(peers, request, log_to, x, q, cache, echo, now, pulled, alive);
	}
	void hear(const Datagram &d, uint64_t now)
	{
		bool back = false;
		peers.hear(d, now, back);
	}
	// how far each node's log is of the lane's request, as they say now
	Far far(uint64_t now) const;
	std::vector<int32_t> candidates(const Name &n, uint64_t now) const;
};


// node 1 at a time, on a shard (-1: none): who has what it lacks by all it heard, and whom it asks
struct At {
	const World &w;
	const uint64_t now;
	Residence res;
	Holders holders;
	Slots slots;	// (none taken, unless the test takes them)
	At(const World &w, uint64_t now, int32_t shard = 1, const Verifier &verify = verify_off)
		: w(w), now(now), res(w.env), holders(w.env, verify, w.peers.ev, w.peers.placement, res), slots(w.env.givers_at_once())
	{
		res.moves_to(shard);
		hears();
	}
	void hears()	// as a run that begins now
	{
		holders.of(&w.request);
		holders.hear({}, now);
	}
	Whom whom(const Want &want, Asked &a)	// (as the asking side goes about it with nothing attached: Asker::whom)
	{
		hears();
		a.looked_at(holders.counterpart(want), false, now);
		if (const Whom gives = who_gives(holders, want, a, slots, now); gives.x >= 0 || want.said)
			return gives;
		return holders.next(want, a, slots, now);
	}
};

inline Far World::far(uint64_t now) const { return At{ *this, now }.holders.far(); }
inline std::vector<int32_t> World::candidates(const Name &n, uint64_t now) const { return At{ *this, now }.holders.all(Want{ n }); }

}	// namespace peers_fixture
