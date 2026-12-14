// Steps (R2): a node that is ready, holds a request's state after step i - 1 and has step i's
// input computes step i. Every node of a shard does; none waits for another of its shard.
//
// A step's input: for stage 0 its tokens (a prompt's chunk from the request, a generated token
// from the step before), for the other stages what the stage before hands on. At each all-reduce the
// compute side gives this shard's partial sum and waits for the sum of the stage's; the protocol gathers
// the other shards' partial sums and has the compute side add them, which gives the sum back to be kept in
// their place (or takes the sum from a node that has it). A partial sum's first bytes may be the node's own (its
// share of a value put together, partial_out), which the sum takes as they are, in rank order: an all-reduce of
// shares alone is an all-gather, one trip. Where that saves time (allreduce_in_slices) the partial sums go in
// slices, one to each shard of the stage: a node gathers its rank's slice of every shard's partial sum (of what is
// added), has the compute side add them, and gives the stage that slice of the sum, its own bytes before it; with
// every slice of the sum, the compute side goes on with the sum. Each node's link down then carries 2 (P - 1) / P
// of what is added at an all-reduce, not P - 1 times. A step waiting at an all-reduce does not hold up
// another request's step: the compute side takes them as independent (yielding, which is all that keeps several
// requests from deadlocking). In the last stage a step whose head runs has one more all-reduce, the head's
// (HEAD_ALLREDUCE): the last stage makes the head's input (its last position, mixed and normed) and each of its
// shards hands it to the stages it is the partner of (hidden_out, Layout::head_from); a node of such a stage gives
// its partner the best token of its shard's rows of the head (of no state: head_made). A partner's partial sum is
// the best of its own rows, then each of those shards' (try_sum), and the best of the last stage's partial sums is
// the step's token. So a node of the last stage whose state is beyond a step has that step's token. A step whose
// token the node has already (computed again) runs without the head.
//
// Stage 0 keeps to the steps in flight: it does not start step i before the last stage has done
// step i - steps_in_flight in this attempt. While tokens are generated that holds by itself (the
// next token comes of the last stage's step); it matters when the input is known ahead: a prompt
// of several chunks, a request recomputed.
#include <algorithm>
#include <cstring>

#include "protocol/node.h"

// how far the last stage is in this attempt: the tokens it made, or its nodes' own records
int32_t NodeProtocol::top(const RequestState &c) const
{
	int32_t t = c.heard.top;
	for (const auto &[x, p] : c.heard.peers)
		if (p.attempt == c.attempt && p.done != NO_STATE && directory[x].shard >= 0 &&
		    lay.last_stage(directory[x].shard))
			t = std::max(t, p.done);
	return t;
}

// step i's input is here, as advance() takes it: on stage 0 a chunk of the prompt (the request known) or the
// token of step i - 1 kept; on the others what the stage before hands on of step i, kept until the step takes it
// (being computed, the step has it)
bool NodeProtocol::has_input(const RequestState &c, int32_t i) const
{
	if (shard < 0 || shard >= lay.S)
		return false;
	if (c.computing.on && c.computing.step == i)
		return true;
	const int g = lay.stage(shard);
	if (g > 0)
		return c.kept.vals.count(Name{ V_HIDDEN, 0, g - 1, i }) > 0;
	if (!c.known.has_req || i > c.known.last)
		return false;
	if (i < c.known.M)
		return true;
	auto it = c.kept.ys.find(i - 1);
	return it != c.kept.ys.end() && it->second.token != NO_TOKEN;
}

void NodeProtocol::advance(RequestState &c)
{
	if (!ready || !c.state.held || c.transfer.snapping)
		return;
	if (c.computing.on) {
		try_sum(c);
		return;
	}
	const int g = lay.stage(shard);
	const int32_t i = c.state.done + 1;
	Job j;
	if (g == 0) {
		if (!c.known.has_req || i > c.known.last)
			return;
		const bool chunk = i < c.known.M;
		if (i > top(c) + in_flight_at(c, i))	// the steps in flight
			return;
		if (i == 0 && set.n_pre > 0 && !admitted(c))	// n_pre: requests in their prompt at once
			return;
		j.pos = c.known.steps.pos(i);
		j.T = c.known.steps.T(i);
		j.final = c.known.steps.final(i);
		j.again = i < c.known.last && c.known.steps.T(i + 1) == j.T;
		if (chunk) {
			j.tokens.assign(c.known.req.prompt.begin() + j.pos, c.known.req.prompt.begin() + j.pos + j.T);
			if (i + 1 < c.known.M) {
				const int32_t at = c.known.steps.pos(i + 1);
				j.next.assign(c.known.req.prompt.begin() + at, c.known.req.prompt.begin() + at + c.known.steps.T(i + 1));
			}
			counts.chunks_ahead_most = std::max(counts.chunks_ahead_most, i - top(c));
		} else {
			if (!has_input(c, i)) {
				wait_for(c);
				return;
			}
			j.tokens = { c.kept.ys.at(i - 1).token };
		}
	} else {
		if (!has_input(c, i)) {
			wait_for(c);
			return;
		}
		auto it = c.kept.vals.find(Name{ V_HIDDEN, 0, g - 1, i });
		const Value &v = it->second;
		const size_t head = 8 + (size_t)v.T * 4;
		if (v.data.size() < head || v.pos != c.state.n_past) {	// logged once: it goes, to be pulled again
			logf("WRONG: request %u step %d: input at %d, the state at %d", c.id, i, v.pos, c.state.n_past);
			c.kept.vals.erase(it);
			wait_for(c);
			return;
		}
		j.pos = v.pos;
		j.T = v.T;
		// at the last stage, a step whose token this node has (computed again: in a recomputation, catching up) runs
		// without the head: its token is the one it has (done), and the head would wait for every shard's rows
		j.final = v.final && !(g == lay.G - 1 && token_of(c, i) != NO_TOKEN);
		j.again = v.again;
		j.tokens.resize(v.T);
		memcpy(j.tokens.data(), v.data.data() + 8, (size_t)v.T * 4);
		j.hidden.assign(v.data.begin() + head, v.data.end());
		c.kept.vals.erase(it);	// used: the nodes that made it keep it
		// a prompt's next chunk whose input is here already: its tokens (a stage with the PLE layer reads its rows ahead)
		if (i + 1 < c.known.M) {
			auto nx = c.kept.vals.find(Name{ V_HIDDEN, 0, g - 1, i + 1 });
			if (nx != c.kept.vals.end() && nx->second.T > 0 && nx->second.data.size() >= 8 + (size_t)nx->second.T * 4) {
				j.next.resize(nx->second.T);
				memcpy(j.next.data(), nx->second.data.data() + 8, (size_t)nx->second.T * 4);
			}
		}
	}
	j.req_id = c.id;
	j.state_version = c.state.version;
	j.step = i;
	// caught up, if it was catching up, once its input came without a pull of it whole (an input pulled whole shows
	// that its push did not come, not that this node is behind: a cut from the pusher makes a node pull every input
	// whole, level with the others or ahead)
	if (c.lag.on && c.lag.pulled != i)
		c.lag.caught = true;
	c.computing.on = true;
	c.computing.step = i;
	c.computing.pos = j.pos;
	c.computing.T = j.T;
	c.computing.final = j.final;
	c.computing.again = j.again;
	c.computing.tokens = j.tokens;
	c.computing.allreduce = -1;
	c.computing.adding = -1;
	c.computing.allreduces_done = 0;
	c.computing.head_rows.clear();
	cmp.compute(std::move(j));
}

// The request the compute side gives back something of, when its state is still the one it was of: of this load,
// and this state of the request (nullptr: a shard left since, a state replaced)
RequestState *NodeProtocol::of_state(uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version)
{
	auto it = requests.find(req_id_);
	if (load_epoch_ != load_epoch || it == requests.end() || state_version != it->second.state.version)
		return nullptr;
	return &it->second;
}

// The request whose step the compute side gives back, when that step is the one this node computes now (nullptr:
// one given up besides)
RequestState *NodeProtocol::computing_step(uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step)
{
	RequestState *c = of_state(load_epoch_, req_id_, state_version);
	return c && c->computing.on && step == c->computing.step ? c : nullptr;
}

void NodeProtocol::partial_out(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step, uint32_t allreduce,
		    std::vector<char> &&partial, size_t own)
{
	now = t;
	RequestState *cp = computing_step(load_epoch_, req_id_, state_version, step);
	if (!cp)
		return;
	RequestState &c = *cp;
	c.computing.allreduce = (int)allreduce;
	c.computing.bytes = partial.size();
	c.computing.own = std::min(own, partial.size());
	c.computing.sliced = allreduce_in_slices(lay, link, set, partial.size(), c.computing.own);
	auto value = [&](std::vector<char> &&d) { return made_here(c, std::move(d)); };
	if (allreduce == HEAD_ALLREDUCE && !lay.head_served(shard).empty()) {	// a partner's: its rows' best, its partial
		c.computing.head_rows = std::move(partial);			// sum once the shards' it is the partner
		c.computing.bytes = c.computing.own = head_partial_bytes(shard);	// of are here (try_sum)
		c.computing.sliced = false;
	} else if (!c.computing.sliced) {
		const Name n{ V_PARTIAL, (uint8_t)allreduce, shard, step };
		made_value(c, n, c.kept.vals[n] = value(std::move(partial)));
	} else {		// its slices of what is added, each a value (its own rank's after this node's own): kept, each but
				// its own rank's pushed to the shard of its rank
		const size_t o = c.computing.own, added = partial.size() - o;
		for (int s = 0; s < lay.P; s++) {
			const ByteRange sl = slice_of(added, s, lay.P);
			std::vector<char> d(partial.begin(), partial.begin() + (long)(s == lay.rank(shard) ? o : 0));
			d.insert(d.end(), partial.begin() + (long)(o + sl.at), partial.begin() + (long)(o + sl.at + sl.size));
			c.kept.vals[Name{ V_PARTIAL, (uint8_t)allreduce, shard, step, (uint8_t)(s + 1) }] = value(std::move(d));
		}
		push_slices(c, allreduce, step);
		for (int s = 0; s < lay.P; s++) {	// the nodes promised a slice (promise)
			const Name n{ V_PARTIAL, (uint8_t)allreduce, shard, step, (uint8_t)(s + 1) };
			Value &v = c.kept.vals[n];
			keep_promises(c, n, [&] { return value_msg(c, n, v); }, v.data.size() <= (size_t)link.datagram_max,
				      [&](int x) { return sent_there(v, x); });
		}
	}
	try_sum(c);
}

// What an all-reduce puts on a node's busiest link, each piece with its header (a value goes in pieces of a datagram;
// from one node, with its parity: parity_to). Whole: a node's link down takes the stage's other P - 1
// partial sums (its link up its own once: a multicast). In slices (of what is added: a partial sum after its own
// bytes): a pusher's link up takes a slice of its partial sum for each node of each other shard (ceil(N / S) a shard
// at most) and its slice of the sum, its own bytes before it, once (a multicast); each node's link down a slice of
// each other shard's partial sum and each other slice of the sum, from each of the shard's nodes that push a slice
// (two: NodeProtocol::pushers_of).
double allreduce_link_bytes(const Layout &lay, const Link &link, const Settings &set, size_t bytes, bool slices, size_t own)
{
	const int P = lay.P, per_shard = (lay.N + lay.S - 1) / lay.S;
	auto sent = [&](size_t b, int from) {	// a value of b bytes from `from` nodes
		const size_t n = pieces_in(b, (size_t)link.datagram_max), parity = n == 1 ? b : (size_t)link.datagram_max + 2;
		const double once = (double)b + (double)n * sizeof(MsgHeader);
		return from * once + (from == 1 && set.push_parity ? (double)(parity + sizeof(MsgHeader)) : 0);
	};
	if (!slices)
		return (P - 1) * sent(bytes, 1);
	const int from = std::max(1, std::min(per_shard, std::max(set.pushers, 2)));
	auto one = [&](size_t b) { return sent(b, from) / from; };	// a value from one of them
	const size_t a = slice_of(bytes - own, P - 1, P).size;		// the largest slice
	return std::max(per_shard * (P - 1) * one(a) + one(own + a), from * (P - 1) * (one(a) + one(own + a)));
}

// An all-reduce goes in slices where they take a node's busiest link less time than the partial sums whole, by more
// than scatter_ms: the slices' sums go out a trip after the slices, once added. So never with P = 2 (a node's links
// carry as much, and a trip more), nor where a pusher's link up takes more for the nodes of the other shards than
// a node's link down saves (P = 3, three nodes a shard), nor a partial sum of a few datagrams at a small P (a decode
// step's 8 KB with P = 3 saves 0.5 ms at 100 Mbit at most); with 16 shards a stage, every one of a partial sum. Only
// what is added word by word (after a node's own bytes: partial_out) is sliced: the head's best token, all its own,
// goes whole, as a value put together of the nodes' shares alone. Every node of the stage has a partial sum of the
// same size and own bytes at an all-reduce, and the same layout: they all choose alike.
bool allreduce_in_slices(const Layout &lay, const Link &link, const Settings &set, size_t bytes, size_t own)
{
	if (!set.allreduce_scatter || lay.P < 2 || own > bytes || (bytes - own) % 4 || (bytes - own) / 4 < (size_t)lay.P)
		return false;
	const double saved = allreduce_link_bytes(lay, link, set, bytes, false, own) - allreduce_link_bytes(lay, link, set, bytes, true, own);
	return saved * 8 / (link.mbit * 1e3) > set.scatter_ms;
}

// A value of this node's making in the step being computed, made now
Value NodeProtocol::made_here(const RequestState &c, std::vector<char> &&d) const
{
	Value v;
	v.data = std::move(d);
	v.pos = c.computing.pos;
	v.T = c.computing.T;
	v.mine = true;
	v.born = now;
	return v;
}

// The bytes of shard q's partial sum of the head: of a shard of the last stage, its rows' best and those of the shards
// whose partner it is; of any other, its rows' best
size_t NodeProtocol::head_partial_bytes(int32_t q) const
{
	return 8 * (1 + lay.head_served(q).size());
}

// The all-reduce's sum is here (from a node that has it): the compute side goes on with it. Or every shard's
// partial sum of it: the compute side adds them, goes on, and gives the sum back (sum_made), which is then kept in
// their place. Meanwhile this node's own is kept (others may pull it), the others' are given away. The head's, on a
// partner: its own partial sum is made first, its rows' best and then each of the shards' whose partner it is, in
// shard order, once they are here (an 8-byte best each, all its own: the compute side takes the best of all).
void NodeProtocol::try_sum(RequestState &c)
{
	if (!c.computing.on || c.computing.allreduce < 0)
		return;
	if (c.computing.sliced) {
		try_slices(c);
		return;
	}
	if (c.computing.adding == c.computing.allreduce)
		return;
	const int g = lay.stage(shard);
	const uint32_t allreduce = (uint32_t)c.computing.allreduce;
	const Name sn{ V_SUM, (uint8_t)allreduce, g, c.computing.step };
	// the head's: the step's token, once this node has it (from a client, or a node of the last stage that did the
	// step), stands for its sum, the best of every shard's rows; its logit is of no use and goes as 0. The nodes of the
	// last stage that have the token run the step without the head (advance): their partial sums never come
	if (const int32_t tok = token_of(c, c.computing.step); allreduce == HEAD_ALLREDUCE && tok != NO_TOKEN && !c.kept.vals.count(sn)) {
		Value v;
		v.data.assign(8, 0);
		memcpy(v.data.data(), &tok, 4);
		v.pos = c.computing.pos;
		v.T = c.computing.T;
		c.kept.vals.emplace(sn, std::move(v));
	}
	auto sum = c.kept.vals.find(sn);
	if (sum != c.kept.vals.end()) {
		summed(c, allreduce, sum->second);
		cmp.sum_in(c.id, c.state.version, c.computing.step, allreduce, std::vector<char>(sum->second.data));
		return;
	}
	const std::vector<int32_t> qs = ar_shards(g, allreduce);	// in the order they are added
	auto partial = [&](int32_t q) { return Name{ V_PARTIAL, (uint8_t)allreduce, q, c.computing.step }; };
	if (!c.computing.head_rows.empty() && !c.kept.vals.count(partial(shard))) {
		std::vector<char> d = c.computing.head_rows;
		for (int32_t q : lay.head_served(shard)) {
			auto it = c.kept.vals.find(partial(q));
			if (it == c.kept.vals.end() || it->second.data.size() != 8) {	// to come (one of another size: pulled again)
				if (it != c.kept.vals.end()) {
					logf("WRONG: request %u step %d: shard %d's best of the head of %zu bytes", c.id, c.computing.step, q,
					     it->second.data.size());
					c.kept.vals.erase(it);
				}
				wait_for(c);
				return;
			}
			d.insert(d.end(), it->second.data.begin(), it->second.data.end());
		}
		made_value(c, partial(shard), c.kept.vals[partial(shard)] = made_here(c, std::move(d)));
	}
	for (int32_t q : qs)
		if (!c.kept.vals.count(partial(q))) {
			wait_for(c);
			return;
		}
	measure();
	const size_t size = c.kept.vals.at(partial(qs[0])).data.size();
	auto bytes = [&](int32_t q) { return allreduce == HEAD_ALLREDUCE ? head_partial_bytes(q) : size; };
	for (int32_t q : qs)
		if (c.kept.vals.at(partial(q)).data.size() != bytes(q)) {	// one is not of this all-reduce: the others'
										// go, pulled again
			logf("WRONG: request %u step %d all-reduce %u: the partial sums do not add up", c.id, c.computing.step, allreduce);
			for (int32_t o : qs)
				if (o != shard)
					c.kept.vals.erase(partial(o));
			wait_for(c);
			return;
		}
	std::vector<std::vector<char>> partials;
	for (int32_t q : qs) {
		auto it = c.kept.vals.find(partial(q));
		if (q == shard)
			partials.push_back(it->second.data);
		else {
			partials.push_back(std::move(it->second.data));
			c.kept.vals.erase(it);
		}
	}
	c.computing.adding = (int)allreduce;
	cmp.add(c.id, c.state.version, c.computing.step, allreduce, std::move(partials));
}

// An all-reduce in slices: this node's rank's slice of the sum, of that slice of every shard's partial sum (added by the
// compute side, its own bytes before it, given back: slice_made), or from a node of its shard that has it; then the
// other slices of the sum, from the nodes of their shards (or any node that has them). With every slice of the sum
// here, the compute side goes on with the sum: the slices' own bytes in rank order, then what they added, one after
// another.
void NodeProtocol::try_slices(RequestState &c)
{
	const int g = lay.stage(shard), r = lay.rank(shard);
	const uint32_t j = (uint32_t)c.computing.allreduce;
	const int32_t i = c.computing.step;
	const size_t own = c.computing.own, added = c.computing.bytes - own;
	auto sum = [&](int s) { return Name{ V_SUM, (uint8_t)j, g, i, (uint8_t)(s + 1) }; };
	if (!c.kept.vals.count(sum(r))) {
		if (c.computing.adding == (int)j) {
			wait_for(c);
			return;
		}
		auto slice = [&](int kk) { return Name{ V_PARTIAL, (uint8_t)j, lay.shard(g, kk), i, (uint8_t)(r + 1) }; };
		for (int kk = 0; kk < lay.P; kk++)
			if (!c.kept.vals.count(slice(kk))) {
				wait_for(c);
				return;
			}
		measure();
		const size_t size = slice_of(added, r, lay.P).size;
		for (int kk = 0; kk < lay.P; kk++)
			if (c.kept.vals.at(slice(kk)).data.size() != size + (kk == r ? own : 0)) {	// one is not of this all-reduce: the
										// others' go, pulled again
				logf("WRONG: request %u step %d all-reduce %u: the slices of the partial sums do not add up", c.id, i, j);
				for (int k = 0; k < lay.P; k++)
					if (lay.shard(g, k) != shard)
						c.kept.vals.erase(slice(k));
				wait_for(c);
				return;
			}
		std::vector<std::vector<char>> slices;
		for (int kk = 0; kk < lay.P; kk++) {
			auto it = c.kept.vals.find(slice(kk));
			if (lay.shard(g, kk) == shard)
				slices.push_back(it->second.data);
			else {
				slices.push_back(std::move(it->second.data));
				c.kept.vals.erase(it);
			}
		}
		c.computing.adding = (int)j;
		cmp.add_slice(c.id, c.state.version, i, j, (uint32_t)r, std::move(slices));
		wait_for(c);	// meanwhile, the other slices of the sum
		return;
	}
	std::vector<const std::vector<char> *> slices;
	for (int s = 0; s < lay.P; s++) {
		auto it = c.kept.vals.find(sum(s));
		if (it == c.kept.vals.end()) {
			wait_for(c);
			return;
		}
		if (it->second.data.size() != own + slice_of(added, s, lay.P).size) {	// not of this all-reduce: it goes,
											// pulled again
			logf("WRONG: request %u step %d all-reduce %u: slice %d of the sum is %zu bytes", c.id, i, j, s,
			     it->second.data.size());
			c.kept.vals.erase(it);
			wait_for(c);
			return;
		}
		slices.push_back(&it->second.data);
	}
	std::vector<char> whole;
	whole.reserve(lay.P * own + added);
	for (const std::vector<char> *d : slices)
		whole.insert(whole.end(), d->begin(), d->begin() + (long)own);
	for (const std::vector<char> *d : slices)
		whole.insert(whole.end(), d->begin() + (long)own, d->end());
	summed_slices(c, j);
	cmp.sum_in(c.id, c.state.version, i, j, std::move(whole));
}

// this node's rank's slice of the sum of an all-reduce of the step being computed, as the compute side added it: kept,
// pushed to the stage
void NodeProtocol::slice_made(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step, uint32_t allreduce,
			      uint32_t slice, std::vector<char> &&s)
{
	now = t;
	RequestState *cp = computing_step(load_epoch_, req_id_, state_version, step);
	if (!cp || s.empty())
		return;
	RequestState &c = *cp;
	if ((int)allreduce != c.computing.allreduce || !c.computing.sliced || (int)slice != lay.rank(shard))
		return;
	if (c.computing.adding == (int)allreduce)
		c.computing.adding = -1;
	const Name n{ V_SUM, (uint8_t)allreduce, lay.stage(shard), step, (uint8_t)(slice + 1) };
	c.kept.coming.erase(n);	// given part of it by another node of its shard: made here whole
	auto [v, fresh] = c.kept.vals.try_emplace(n);
	if (fresh) {
		v->second.data = std::move(s);
		v->second.pos = c.computing.pos;
		v->second.T = c.computing.T;
		v->second.mine = true;
		v->second.born = now;
		push(c, n, v->second);
	}
	try_sum(c);
}

// the sum of an all-reduce of the step being computed, as the compute side added it
void NodeProtocol::sum_made(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step, uint32_t allreduce,
			    std::vector<char> &&s)
{
	now = t;
	RequestState *cp = computing_step(load_epoch_, req_id_, state_version, step);
	if (!cp || s.empty() || (int)allreduce < cp->computing.allreduces_done)
		return;
	RequestState &c = *cp;
	if (c.computing.adding == (int)allreduce)
		c.computing.adding = -1;
	Value v;
	v.data = std::move(s);
	v.pos = c.computing.pos;
	v.T = c.computing.T;
	summed(c, allreduce, c.kept.vals.emplace(Name{ V_SUM, (uint8_t)allreduce, lay.stage(shard), step }, std::move(v)).first->second);
}

// The all-reduce has its sum, kept: the others' partial sums of it go, the step goes on. This node's own stays
// until it has the sum of its next all-reduce: the nodes it went to pull the pieces of it they lost from this
// node (the pieces came from it), and are given those pieces, not the sum whole (pull_msg).
void NodeProtocol::summed(RequestState &c, uint32_t allreduce, Value &sum)
{
	if (!sum.mine) {	// this node's partial sum of it is computed now
		sum.mine = true;
		sum.born = now;
	}
	auto own = c.kept.vals.find(Name{ V_PARTIAL, (uint8_t)allreduce, shard, c.computing.step });
	if (own != c.kept.vals.end() && sum.pushed.empty()) {	// to whom it was pushed (rule L): the sum stands for it
		sum.pushed = own->second.pushed;
		sum.out = own->second.out;
	}
	gone_partials(c, allreduce);
}

// The all-reduce has its sum: the others' partial sums of it (or their slices) go, and what was coming of it, the
// step goes on. This node's own stays until it has the sum of its next all-reduce (its slices too); its partial sum
// of the head, on a stage before the last, until trimmed (made of no step of its own).
void NodeProtocol::gone_partials(RequestState &c, uint32_t allreduce)
{
	const int32_t i = c.computing.step;
	auto of = [&](const Name &n) { return n.kind == V_PARTIAL && n.allreduce == allreduce && n.step == i; };
	auto own_head = [&](const Name &n) { return head_partial(n) && !lay.last_stage(shard); };
	std::erase_if(c.kept.vals, [&](const auto &kv) {
		return kv.first.kind == V_PARTIAL && !own_head(kv.first) && (kv.first.at == shard ? !of(kv.first) : of(kv.first));
	});
	std::erase_if(c.kept.coming, [&](const auto &kv) {
		return of(kv.first) || (kv.first.kind == V_SUM && kv.first.allreduce == allreduce && kv.first.step == i);
	});
	if (c.computing.allreduce == (int)allreduce)
		c.computing.allreduce = -1;
	c.computing.allreduces_done = std::max(c.computing.allreduces_done, (int)allreduce + 1);
	counts.allreduce_sums++;
}

// The all-reduce in slices has its sum: each slice of it stands for this node's slice of its partial sum (it is
// given when a node pulls that: to whom that was pushed, by rule L, the slice stands for it too), and for the
// others' slices of its rank.
void NodeProtocol::summed_slices(RequestState &c, uint32_t allreduce)
{
	const int g = lay.stage(shard);
	for (int s = 0; s < lay.P; s++) {
		Value &sum = c.kept.vals.at(Name{ V_SUM, (uint8_t)allreduce, g, c.computing.step, (uint8_t)(s + 1) });
		if (!sum.mine) {
			sum.mine = true;
			sum.born = now;
		}
		auto own = c.kept.vals.find(Name{ V_PARTIAL, (uint8_t)allreduce, shard, c.computing.step, (uint8_t)(s + 1) });
		if (own != c.kept.vals.end() && sum.pushed.empty() && s != lay.rank(shard)) {
			sum.pushed = own->second.pushed;
			sum.out = own->second.out;
		}
	}
	gone_partials(c, allreduce);
}

// What the step being computed hands on (a stage's to the next, the last stage's input to the head): the prompt's
// steps and the last step, the step's tokens, then the bytes
Value NodeProtocol::handed_on(const RequestState &c, const std::vector<char> &hidden) const
{
	Writer w;
	w.put<int32_t>(c.known.M);
	w.put<int32_t>(c.known.last);
	for (int32_t tok : c.computing.tokens)
		w.put<int32_t>(tok);
	w.d.insert(w.d.end(), hidden.begin(), hidden.end());
	Value v;
	v.data = std::move(w.d);
	v.pos = c.computing.pos;
	v.T = c.computing.T;
	v.final = c.computing.final;
	v.again = c.computing.again;
	v.mine = true;
	v.born = now;
	return v;
}

// The last stage's input to the head of the step being computed (its last position, mixed and normed), before the
// head's all-reduce: kept as what the last stage hands on, and pushed to the nodes of the stages whose partner this
// shard is, which compute their rows of the head of it (head_made). With one stage no other node takes it.
void NodeProtocol::hidden_out(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step,
			      std::vector<char> &&hidden)
{
	now = t;
	RequestState *cp = computing_step(load_epoch_, req_id_, state_version, step);
	if (!cp || lay.G < 2 || !lay.last_stage(shard))
		return;
	RequestState &c = *cp;
	const Name n{ V_HIDDEN, 0, lay.G - 1, step };
	if (!c.kept.vals.count(n))
		made_value(c, n, c.kept.vals[n] = handed_on(c, hidden));
}

// On a node of a stage before the last, the head's input of a step that came, of which its rows are not computed yet
// (takes_head_input): to the compute side, one at a time, the earliest first. Of no state: whatever this node holds
// of the request
void NodeProtocol::head_next(RequestState &c)
{
	if (!ready || shard < 0 || lay.last_stage(shard) || c.head.step != NO_STATE)
		return;
	for (auto it = c.kept.vals.lower_bound(Name{ V_HIDDEN, 0, lay.G - 1, INT32_MIN });
	     it != c.kept.vals.end() && it->first.kind == V_HIDDEN && it->first.at == lay.G - 1;) {
		const Value &v = it->second;
		const size_t head = 8 + (size_t)std::max(v.T, 0) * 4;
		if (v.data.size() < head) {	// logged once: it goes, to be pulled again
			logf("WRONG: request %u step %d: the head's input of %zu bytes, %d tokens", c.id, it->first.step, v.data.size(), v.T);
			it = c.kept.vals.erase(it);
			continue;
		}
		c.head.step = it->first.step;
		cmp.head(c.id, c.head.step, std::vector<char>(v.data.begin() + (long)head, v.data.end()));
		return;
	}
}

// the compute side's best token of this shard's rows of the head, of the head's input of step `step`: kept as this
// node's partial sum of the head's all-reduce (made here: R3), pushed to its stage's partner, the nodes promised told
void NodeProtocol::head_made(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, int32_t step, std::vector<char> &&best)
{
	now = t;
	auto it = requests.find(req_id_);
	if (load_epoch_ != load_epoch || it == requests.end() || it->second.head.step != step)
		return;
	RequestState &c = it->second;
	c.head.step = NO_STATE;
	const Name e{ V_HIDDEN, 0, lay.G - 1, step }, n{ V_PARTIAL, HEAD_ALLREDUCE, shard, step };
	auto in = c.kept.vals.find(e);
	if (best.size() == 8 && !c.kept.vals.count(n)) {
		Value v;
		v.data = std::move(best);
		if (in != c.kept.vals.end()) {
			v.pos = in->second.pos;
			v.T = in->second.T;
		}
		v.final = true;
		v.mine = true;
		v.born = now;
		counts.heads++;
		made_value(c, n, c.kept.vals[n] = std::move(v));
	} else if (best.size() != 8)
		logf("WRONG: request %u step %d: the head's best of %zu bytes", c.id, step, best.size());
	c.kept.vals.erase(e);
	head_next(c);
	wait_for(c);
}

void NodeProtocol::done(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step, Done &&d)
{
	now = t;
	RequestState *cp = computing_step(load_epoch_, req_id_, state_version, step);
	if (!cp)
		return;
	RequestState &c = *cp;
	c.computing.on = false;
	c.computing.allreduce = -1;
	c.computing.allreduces_done = 0;
	c.state.done = step;
	c.state.n_past = c.computing.pos + c.computing.T;
	unblock(c);
	c.wait.block.clear();
	const int g = lay.stage(shard);
	if (g < lay.G - 1) {		// what this stage hands on: the same bits on every shard of it
		const Name n{ V_HIDDEN, 0, g, step };
		made_value(c, n, c.kept.vals[n] = handed_on(c, d.hidden));
	} else		// the last stage: the step's token (a prompt's chunk before its last gives none; a step run without the
			// head, its token known, the one it has)
		set_token(c, step, d.has_token ? d.token : token_of(c, step), c.attempt, true);
	measure();
	trim(c);
	// a checkpoint (C1, checkpoints.cpp); a state asked for while the step ran
	take_checkpoint(c, step);
	if ((c.checkpoints.taking == step || !c.transfer.asked_by.empty()) && !c.transfer.snapping && usable(c)) {
		c.transfer.snapping = true;
		cmp.snapshot(c.id, c.state.version);
		return;
	}
	advance(c);
}

// every tick: what nobody can need any more goes; the whole state asked for; what it waits for pulled
// for by name; a dead end found
void NodeProtocol::tick_request(RequestState &c)
{
	head_next(c);
	if (c.state.held && top(c) != c.kept.trimmed)	// the last stage has gone on: what nobody can need goes
		trim(c);
	else if (!c.state.held)
		trim_heads(c);
	// A state that cannot go on is kept and said to be so, until a node of the same shard gives its
	// own, whole (state transfer), or a greater attempt comes (R6). A state so far behind the
	// last stage that the values of its next step have most likely gone asks too: that is a guess,
	// so it only asks (taking a state farther on loses nothing); it stays usable until it has
	// pulled the value and found its dead end. So does one that has waited a poll period while
	// a node of its shard is farther on: when everything has stopped (a shard without a node), the
	// nodes of a shard come to hold the same state of every request, and all but one can go.
	// C6: its own checkpoint, when it has no state, one that cannot go on, or one behind its own checkpoint within the
	// bound (best_source)
	from_checkpoint(c);
	if (!c.state.held || c.wait.stuck || behind(c) || lags(c)) {
		if (set.state_transfer && reached(c.transfer.t_asked + c.transfer.gap) && !state_coming(c)) {
			c.transfer.t_asked = now;
			c.transfer.gap = std::min<uint64_t>(ms_ns(set.poll_ms), std::max<uint64_t>(ms_ns(set.wait_in_ms), c.transfer.gap * 2));
			Msg q = msg(K_STATE_REQ, c.id, c.attempt);
			q.h.step = (uint32_t)(c.state.held ? c.state.done : NO_STATE);	// only a state farther on is of use
			for (int x : state_asked(c))
				ask_to(x, Msg(q));
		}
		if (!c.state.held && !fetching(c))
			return;
	} else {
		c.transfer.gap = 0;
		c.transfer.tried.clear();
	}
	if (c.state.held)
		advance(c);
	wait_for(c);
	if (c.wait.block.empty()) {
		pull_pieces(c);		// what is lost of the values coming ahead
		return;
	}
	const uint64_t wait = wait_of(c.wait.block[0]);
	// The nodes that make a value on the shard it comes from are asked first. When none of them gives hope (it is not
	// there, its record says the value will not come from it, or it is silent: asked again and overdue still,
	// it is not relied on, though not taken as gone), everyone who can have it is asked. A maker cut off or
	// gone in the middle of its push holds the value back no longer than two of its answers' times: the nodes
	// that took the value from it before give it.
	if (!c.wait.wide && reached(c.wait.t_block + wait))
		for (const Name &n : c.wait.block) {
			if (n.kind == V_REQ)
				continue;
			bool hope = false;
			auto no = c.wait.no.find(n);
			for (int x : targets(c, n, false)) {
				if (x >= lay.N || !there(x) || !makes(directory[x].shard, n) || silent(c, x))
					continue;
				bool gave_up = false;
				if (no != c.wait.no.end()) {
					auto a = no->second.find(x);
					gave_up = a != no->second.end() && (a->second == PASSED || a->second == NO_HOPE);
				}
				hope = hope || !gave_up;
			}
			if (!hope) {
				c.wait.wide = true;	// the nodes it adds are asked at once (ask_due)
				break;
			}
		}
	// a dead end is looked for once everyone who can have the value has had the time to answer: since
	// it was asked of everyone, and since the answers last changed (a node not heard for a while, as
	// after a cut, counts as gone until it answers: the first answers back must not end the wait for it). A
	// checkpoint at one is remembered with the holders that said they have not, and the next farthest is taken
	// (C6: best_source); a value of the step, the state cannot go on
	if (c.wait.t_wide && reached(std::max(c.wait.t_wide, c.wait.t_no) + wait))
		for (const Name &n : c.wait.block) {
			if (n.kind == V_CHECKPOINT) {
				if (dead_checkpoint(c, n.step) || !dead_end(c, n))
					continue;
				std::set<int> &no = c.checkpoints.dead[n.step];
				for (const auto &[x, a] : c.wait.no.at(n))
					no.insert(x);
				logf("request %u: its shard's checkpoint at step %d is at a dead end (attempt %llu), the last stage at %d",
				     c.id, n.step, (unsigned long long)attempt_count(c.attempt), top(c));
				continue;
			}
			if (c.wait.stuck || !dead_end(c, n))
				continue;
			c.wait.stuck = true;
			c.wait.t_unusable = now;
			logf("request %u: a dead end at step %d (attempt %llu): value %d.%d%s of %d, the last stage at %d", c.id, n.step,
			     (unsigned long long)attempt_count(c.attempt), n.kind, n.allreduce,
			     n.slice ? (" slice " + std::to_string(n.slice - 1)).c_str() : "", n.at, top(c));
			break;
		}
	// R4: what is missing of the values partly in, and of those a node said it has, pulled: the pieces known
	// lost at once, the rest once the link is quiet (pull_pieces); the others asked about once nothing more
	// comes of what it waits for, each node again by its answers (pull)
	pull_pieces(c);
	pull(c);
}

bool NodeProtocol::lags(const RequestState &c) const
{
	if (!c.state.held || c.wait.block.empty() || !reached(c.wait.t_block + ms_ns(set.poll_ms)))
		return false;
	for (const auto &[x, p] : c.heard.peers)
		if (x != id && directory[x].shard == shard && directory[x].ready && there(x) && p.attempt == c.attempt &&
		    p.usable && p.done > c.state.done)
			return true;
	return false;
}

// State transfer: a node without a usable state of a request asks the nodes of its own
// shard for theirs; one whose state is usable gives it whole, taken between two steps. It asks
// them as a checkpoint is asked of its holders (ask_order): those whose record says they are
// farther on first, one more each time, those asked before again (a question or its answer may be
// lost). One copy comes, not one from each node of the shard: a state is large, and a second copy
// adds to the links what the first is waiting behind. The state goes as a checkpoint goes (D3,
// checkpoints.cpp): in pieces, behind everything else its giver sends, said to be on its way and until
// when; while it is, the node asks no other (state_coming).
std::vector<int> NodeProtocol::state_asked(RequestState &c)
{
	std::vector<int> can;
	for (int x : directory.holders(shard))
		if (x != id && x < lay.N)
			can.push_back(x);
	auto farther = [&](int x) {
		auto p = c.heard.peers.find(x);
		return p != c.heard.peers.end() && p->second.attempt == c.attempt && p->second.usable &&
		       (!c.state.held || p->second.done > c.state.done);
	};
	std::vector<int> out;
	bool one_more = false;
	for (int x : ask_order(std::move(can), c.id, [&](int x) { return farther(x) ? 1 : 0; },
			       [&](int x) { return pushes_here(c, x, true); }))
		if (c.transfer.tried.count(x))
			out.push_back(x);
		else if (!one_more) {
			one_more = true;
			c.transfer.tried.insert(x);
			out.push_back(x);
		}
	return out;
}

// D3: a state a node said is on its way to this one, or whose pieces come, from a node that is there, that this node
// would still take: it asks no other meanwhile. Pieces whose giver is gone, or said it has them not, or sent none
// and answered no pull for gone_ms, go (checkpoint_pieces), and the node asks again.
bool NodeProtocol::state_coming(const RequestState &c) const
{
	if (c.transfer.from >= 0 && now < c.transfer.until && there(c.transfer.from) && takes_state(c, c.transfer.step))
		return true;
	for (const auto &[n, k] : c.kept.coming)
		if (n.kind == V_STATE && takes_state(c, n.step))
			for (const auto &[x, i] : k.from)
				if (there(x))
					return true;
	return false;
}

// a whole state after step `step` of this node's shard: taken when it has none, or one less far (a node whose
// state cannot go on takes only one farther on: one as far would come to the same dead end)
bool NodeProtocol::takes_state(const RequestState &c, int32_t step) const
{
	return set.state_transfer && ready && (!c.state.held || step > c.state.done);
}

// D3: a state it gives to node x is on its way: x is told so, and until when it will have left this node's link up
// (aux: 1 + the milliseconds, as a "no"'s NAME_COMING), the way x's ask came
void NodeProtocol::say_state_coming(const RequestState &c, int x, int through, const Name &n)
{
	const uint64_t until = given_until({ c.id, n, x });
	Msg a = msg(K_STATE, c.id, c.attempt);
	set_name(a.h, n);
	a.h.aux = (int32_t)std::min<uint64_t>((until > now ? until - now : 0) / 1000000 + 1, INT32_MAX);
	answer_via(x, through, std::move(a), false);
}

void NodeProtocol::state_req_msg(RequestState &c, const Msg &m)
{
	if (!set.state_transfer || m.h.src >= lay.N || m.h.from != shard)	// not of this shard
		return;
	c.heard.state_asked[m.h.src] = now;	// it is catching up (catching_up)
	if (!usable(c) || c.state.done <= (int32_t)m.h.step)	// or it is as far as this node
		return;
	// D3: a state given to it and still of use is on its way: not given again, it is told so
	if (auto g = c.transfer.given.find(m.h.src);
	    g != c.transfer.given.end() && g->second.step > (int32_t)m.h.step && given_coming({ c.id, g->second, m.h.src })) {
		say_state_coming(c, m.h.src, via, g->second);
		return;
	}
	c.transfer.asked_by[m.h.src] = via;
	if (!c.transfer.snapping && !c.computing.on) {
		c.transfer.snapping = true;
		cmp.snapshot(c.id, c.state.version);
	}
}

// D3: the rest of a whole state it gave to node src (the pieces w wants: a window src asks, or those it lost), from
// its bytes while it has them, behind what else it sends, the way the pull came; asked whole, nothing while it is
// on its way to src; pieces asked that wait here still for src, not again (waiting). False: they are gone.
bool NodeProtocol::give_state(const RequestState &c, const Want &w, int src, bool *waiting)
{
	const Name &n = w.name;
	auto g = up.bytes(c.id, n);
	if (!g)
		return false;
	if (w.how != WANT_THESE && given_coming({ c.id, n, src }))
		return true;
	Msg a = msg(K_STATE, c.id, c.attempt);
	set_name(a.h, n);
	counts.states_given_bytes += send_given({ c.id, n, src }, via, a.h, *g, w.how == WANT_THESE ? &w : nullptr, waiting);
	pace();
	return true;
}

void NodeProtocol::snapshot_ready(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t n_past,
			  std::vector<char> &&blob)
{
	now = t;
	RequestState *cp = of_state(load_epoch_, req_id_, state_version);
	if (!cp)
		return;
	RequestState &c = *cp;
	c.transfer.snapping = false;
	const bool now_ = usable(c) && n_past == c.state.n_past && !c.computing.on, transfer = now_ && !c.transfer.asked_by.empty();
	if (c.checkpoints.taking == c.state.done && now_)	// C1: the checkpoint (a copy only if a snapshot is asked too)
		checkpoint_ready(c, transfer ? std::vector<char>(blob) : std::move(blob));
	c.checkpoints.taking = NO_STATE;
	if (transfer) {
		// D3: Z(q, i) with every token it has and the values it made (transfer_values), packed once, in pieces behind
		// everything else this node sends, to each node that asked, the way its ask came; each told at once that it
		// is on its way, and until when. A copy of its own (Name::copy): what the node has by now may differ from
		// what an earlier copy of the step carries (the tokens and the head's rows it has made since), and a node
		// that asked for that one may still be putting it together. Its number is one none of this step's copies
		// whose bytes are still here has; one whose bytes are gone is no longer given, and its pieces go at its takers
		// when nothing more of them comes (checkpoint_pieces) long before 256 more copies are packed
		Name n{ V_STATE, 0, shard, c.state.done };
		for (int k = 0; k < 256; k++) {
			n.copy = ++state_copy;
			if (!up.bytes(c.id, n))
				break;
		}
		auto data = std::make_shared<const std::vector<char>>(pack_snapshot(state_of(c, INT32_MAX, std::move(blob), set.transfer_values)));
		up.keep(c.id, n, data);
		Msg m = msg(K_STATE, c.id, c.attempt);
		set_name(m.h, n);
		for (const auto &[x, through] : c.transfer.asked_by) {
			counts.states_given++;
			counts.states_given_bytes += send_given({ c.id, n, x }, through, m.h, *data, nullptr);
			c.transfer.given[x] = n;
		}
		pace();
		for (const auto &[x, through] : c.transfer.asked_by)
			say_state_coming(c, x, through, n);
	}
	c.transfer.asked_by.clear();
	advance(c);
}

// A whole state of this node's shard given to it, Z(q, d), or a piece of it, or word that it is on its way (no data):
// put together of the giver's copy, the rest asked of the giver at this node's pace (bulk_asks, checkpoint_pieces);
// whole, taken if it still would be (takes_state)
void NodeProtocol::state_msg(RequestState &c, Msg &m)
{
	const Name n = value_name(m.h);
	const int32_t d = n.step;
	if (n.kind != V_STATE || n.at != shard || m.h.attempt != c.attempt || m.h.src >= lay.N)
		return;
	if (!takes_state(c, d)) {	// what came of it goes
		c.kept.coming.erase(n);
		return;
	}
	if (m.data.empty() && !m.h.part) {	// D3: on its way from m.h.src, until then (and quiet_ms after)
		c.transfer.from = m.h.src;
		c.transfer.step = d;
		c.transfer.until = now + (uint64_t)std::max(m.h.aux - 1, 0) * 1000000 + ms_ns(set.quiet_ms);
		return;
	}
	if (!piece_in(c, n, m))
		return;
	Snapshot s;
	if (!unpack_snapshot(m.data, s))
		return;
	logf("request %u: takes node %d's state at step %d (had %s)", c.id, m.h.src, d,
	     !c.state.held ? "none" : c.wait.stuck ? "one it could not go on from" : "one less far");
	take_state(c, d, std::move(s));
}

// what a state is made of, with the tokens this node has of the steps up to `upto` (D1: a checkpoint's); with
// `values` (a state given, transfer_values), the values it made that it keeps, of the steps up to its own: what computing those
// steps would have left on the node taking it (R3), whatever other nodes hold. Leaving out those another node there
// holds by its record trusts a record up to gone_ms old: a node of the stage killed a moment before counts as a
// holder, and its stage's sums go with the giver
Snapshot NodeProtocol::state_of(const RequestState &c, int32_t upto, std::vector<char> &&blob, bool values) const
{
	Snapshot s;
	s.M = c.known.M;
	s.last = c.known.last;
	s.n_past = c.state.n_past;
	for (const auto &[st, y] : c.kept.ys)
		if (st <= upto && y.token != NO_TOKEN)
			s.tokens.push_back({ st, y.token });
	if (values)
		for (const auto &[n, v] : c.kept.vals)
			if (v.mine && n.step <= c.state.done)
				s.vals.push_back(SnapValue{ n, v.pos, v.T, v.final, v.again, v.data });
	s.blob = std::move(blob);
	return s;
}

// The state after step `step` replaces whatever this node had of the request; the compute side
// is given its blob, and the steps after it go on
void NodeProtocol::take_state(RequestState &c, int32_t step, Snapshot &&s)
{
	if (c.state.held || c.computing.on || c.head.step != NO_STATE)
		cmp.forget(c.id);
	c.head.step = NO_STATE;		// the head's rows being computed, forgotten too: given again (head_next)
	c.state.version++;
	c.state.held = true;
	c.computing.on = c.transfer.snapping = false;
	c.checkpoints.taking = NO_STATE;
	c.computing.allreduce = -1;
	c.computing.allreduces_done = 0;
	c.state.done = step;
	c.state.n_past = s.n_past;
	lag_begins(c);
	c.wait.block.clear();
	unblock(c);
	c.transfer.asked_by.clear();
	c.transfer.gap = 0;
	c.transfer.tried.clear();
	c.transfer.from = -1;
	c.transfer.until = 0;
	shape_in(c, s.M, s.last);
	for (const auto &[st, tok] : s.tokens)
		set_token(c, st, tok, 0, false);
	// transfer_values: the values its giver made and kept, as made here: given when pulled as their maker would (R3), gone
	// when trimmed as its own are; one it has already stays
	for (SnapValue &x : s.vals) {
		if (x.n.step > step || c.kept.vals.count(x.n))
			continue;
		Value v;
		v.data = std::move(x.data);
		v.pos = x.pos;
		v.T = x.T;
		v.final = x.final;
		v.again = x.again;
		v.mine = true;
		v.born = v.out = now;
		c.kept.vals[x.n] = std::move(v);
	}
	cmp.restore(c.id, c.state.version, c.state.n_past, std::move(s.blob));
	trim(c);
	head_next(c);
	advance(c);
}

// the compute side could not keep the state (a blob that is not one of its shard, a step that
// failed): as if it had none
void NodeProtocol::lost(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version)
{
	now = t;
	RequestState *c = of_state(load_epoch_, req_id_, state_version);
	if (!c)
		return;
	logf("request %u: the compute side lost its state at step %d", req_id_, c->state.done);
	drop_state(*c);
}

std::string NodeProtocol::describe_wait(const RequestState &c) const
{
	std::string w;
	for (const Name &b : c.wait.block) {
		char one[64];
		if (b.slice)	// a slice: its number after the all-reduce's
			snprintf(one, sizeof(one), " %d.%d:%d@%d/%d[", b.kind, b.allreduce, b.slice - 1, b.at, b.step);
		else
			snprintf(one, sizeof(one), " %d.%d@%d/%d[", b.kind, b.allreduce, b.at, b.step);
		w += one;
		auto no = c.wait.no.find(b);
		if (no != c.wait.no.end())
			for (const auto &[x, a] : no->second)
				w += std::to_string(x) + ":" + std::to_string((int)a) + " ";
		w += "]";
		if (w.size() > 300) {
			w += " ...";
			break;
		}
	}
	char buf[512];
	snprintf(buf, sizeof(buf), "attempt %llu step %d%s (%s%s%s, all-reduce %d, last stage at %d, waits for%s)",
		 (unsigned long long)attempt_count(c.attempt), c.state.done, c.state.held ? "" : " (no state)",
		 c.computing.on ? "computing" : "between steps", c.wait.wide ? ", pulling from everyone" : "", c.wait.stuck ? ", at a dead end" : "",
		 c.computing.allreduce, top(c), w.c_str());
	return buf;
}
