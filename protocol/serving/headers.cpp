#include "protocol/serving/headers.h"

#include <algorithm>
#include <iterator>
#include <utility>

#include "protocol/base/formats.h"
#include "protocol/transport/datagram.h"

namespace protocol {

void Headers::Run::take(int32_t i)
{
	ahead.insert(std::upper_bound(ahead.begin(), ahead.end(), i), i);
	auto next = ahead.begin();
	for (; next != ahead.end() && *next == in_order; ++next)
		in_order++;
	ahead.erase(ahead.begin(), next);
}

bool Headers::Place::has(int32_t step) const
{
	return n_gen > 0 && step >= first && held.has(step - first);
}

bool Headers::Place::take(int32_t step)
{
	if (step < first || step >= first + n_gen || has(step))
		return false;
	held.take(step - first);
	return true;
}

bool Headers::Place::wrote(int32_t step)
{
	if (!has(step) || stored.has(step - first))
		return false;
	stored.take(step - first);
	return true;
}

const Headers::Place *Headers::latest(const RequestId &r) const
{
	const auto p = places_.find(r.requester);
	return p != places_.end() && p->second.request == r ? &p->second : nullptr;
}

bool Headers::ended(const RequestId &r) const
{
	const auto p = places_.find(r.requester);
	return p != places_.end() && r.number < p->second.request.number;
}

// ---- what it is made of

// The node has heard of r. This is the only merge rule: of a requester's numbers the greater stands. The requests
// before r ended: they are dropped, from memory now, from the storage once the mark that says so has been put. Their
// logs are dropped whether the request itself came here or not: a node not on the last stage holds values it made for a
// request it only heard named.
void Headers::take(const RequestId &r)
{
	if (!r)
		return;
	next_ = std::max(next_, r.number + 1);
	Place &p = places_.try_emplace(r.requester, r.requester).first->second;
	if (r.number <= p.request.number)
		return;
	const RequestId before = std::exchange(p.request, r);
	const bool was_here = p.n_gen > 0;
	p.first = p.n_gen = 0;
	p.held = p.stored = {};
	p.most_at = -1, p.most = 0;
	open_.erase(r.requester);
	computed_.erase(r.requester);
	queue_.erase(before);
	if (held_ && held_->id == before)
		held_.reset();
	note(p);
	if (was_here) {
		drop_stored(header_log(before));
		losses_++;
	}
	logs_.over(RequestId{ r.requester, r.number - 1 }, store_);	// every request of the requester before r
}

// What is written of a requester: its latest number and, once the request itself is here, where its tokens have their
// places. The order of writes is the invariant: the request itself (put) before the mark that says it is here; the mark
// of a greater number before the header and the logs of the one before are dropped (take). So whenever the process
// stops, a request the marks say is here is here, or was being dropped.
void Headers::note(Place &p)
{
	const RequestMark m{ p.request, p.first, p.n_gen };
	if (m == p.put)
		return;
	p.put = m;
	store_.mark_put(m);
}

void Headers::hear(int32_t from, std::span<const Said> said, uint32_t next)
{
	next_ = std::max(next_, next);
	for (const Said &s : said) {
		take(s.request);
		const auto i = places_.find(s.request.requester);
		if (i == places_.end())
			continue;
		Place &p = i->second;
		const int32_t has = s.request == p.request ? std::max(s.tokens, 0) : 0;
		if (has >= p.most || from == p.most_at)
			p.most_at = from, p.most = has;
	}
}

bool Headers::put(const Name &n, std::vector<char> &&bytes)
{
	Place *p = latest(n.request);
	const Bytes b = std::make_shared<const std::vector<char>>(std::move(bytes));
	int32_t token;
	if (!p || !(n.kind == Kind::request ? take_request(*p, *b) : n.kind == Kind::token && decode_token(*b, token) && p->take(n.step)))
		return false;
	store_.log_put(header_log(n.request), n, b);
	remember(n, b);
	if (n.kind == Kind::request) {
		enter(*p);
		note(*p);
	} else if (p->held.in_order == p->n_gen)
		queue_.erase(p->request);
	return true;
}

// The request itself arrived: from it follows where its tokens have their places.
bool Headers::take_request(Place &p, const std::vector<char> &bytes)
{
	Request q;
	if (p.n_gen || !decode_request(bytes, q) || q.id != p.request || !fits((int)q.prompt.size(), q.chunk_len, q.n_gen, n_ctx_))
		return false;
	p.first = RequestSteps((int)q.prompt.size(), q.chunk_len, q.n_gen).M() - 1;
	p.n_gen = q.n_gen;
	return true;
}

void Headers::enter(Place &p)
{
	open_.insert(p.request.requester);
	if (p.held.in_order < p.n_gen)
		queue_.insert(p.request);
}

bool Headers::wrote(const LogId &id, const Name &n)
{
	Place *p = of_header(id) && n.kind == Kind::token ? latest(id.request) : nullptr;
	return p && p->wrote(n.step) && complete(id.request.requester);
}

// Every token is written in the header: the request's logs were only for making them, and are dropped.
bool Headers::complete(int32_t requester)
{
	const Place &p = places_.at(requester);
	if (!p.n_gen || p.stored.in_order < p.n_gen)
		return false;
	open_.erase(requester);
	computed_.insert(requester);
	logs_.over(p.request, store_);
	return true;
}

bool Headers::wrote(const RequestMark &m)
{
	const auto i = places_.find(m.request.requester);
	if (i == places_.end())	// not a mark this process put
		return false;
	i->second.written = m;
	return true;
}

// The marks say which number each requester is at, and whether that request is here; the names in its header's log say
// which tokens it has. Whatever else the storage holds, a header or a log, was being dropped, or belongs to a mark that
// was not written.
void Headers::found(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored)
{
	for (const RequestMark &m : marks) {
		next_ = std::max(next_, m.request.number + 1);
		Place &p = places_.try_emplace(m.request.requester, m.request.requester).first->second;
		p.request = m.request;
		p.put = p.written = m;
	}
	for (const StoredLog &l : stored) {
		if (!of_header(l.id))
			continue;
		Place *p = latest(l.id.request);
		if (!p || !p->put.n_gen) {
			drop_stored(l.id);
			continue;
		}
		p->first = p->put.first;
		p->n_gen = p->put.n_gen;
		for (const Name &n : l.names)
			if (n.kind == Kind::token && p->take(n.step))
				p->wrote(n.step);
		enter(*p);
		complete(l.id.request.requester);
	}
	// a mark may have been written with its request still on the way to the storage, and the request dropped before
	// it was written: then the request is not here
	for (auto &[q, p] : places_)
		if (!p.n_gen)
			p.put = p.written = RequestMark{ p.request, 0, 0 };
	std::set<RequestId> over;
	for (const auto &[id, log] : logs_.all())
		if (!unfinished(id.request))
			over.insert(id.request);
	for (const RequestId &r : over)
		logs_.over(r, store_);
}

// ---- what the node decides by

int32_t Headers::tokens(const RequestId &r) const
{
	const Place *p = latest(r);
	return p ? p->held.in_order : 0;
}

int32_t Headers::lacks_from(const RequestId &r) const
{
	const Place *p = latest(r);
	return p && p->n_gen ? p->first + p->held.in_order : 0;
}

bool Headers::lacks(const Said &s) const
{
	const Place *p = latest(s.request);
	return p && s.tokens > (p->n_gen ? p->held.in_order : -1);
}

// ---- the request it computes, in memory

void Headers::compute(const std::optional<RequestId> &r)
{
	if (held_ ? r && held_->id == *r : !r)
		return;
	held_.reset();
	came_.clear();
	if (!r)
		return;
	held_.emplace().id = *r;
	const Place *p = latest(*r);
	if (!p || !p->n_gen)	// the request itself is not here yet: it comes through put
		return;
	read(request_name(*r), true);
	for (int32_t i = 0; i < p->held.in_order; i++)
		read(token_name(*r, p->first + i), true);
	for (int32_t i : p->held.ahead)
		read(token_name(*r, p->first + i), true);
}

void Headers::remember(const Name &n, Bytes bytes)
{
	if (!held_ || held_->id != n.request || in_memory(n))
		return;
	if (n.kind == Kind::request) {
		if (!decode_request(*bytes, held_->req))
			return;
		held_->steps = RequestSteps((int)held_->req.prompt.size(), held_->req.chunk_len, held_->req.n_gen);
		held_->bytes = std::move(bytes);
	} else {
		int32_t token;
		if (!decode_token(*bytes, token))
			return;
		held_->tokens.emplace(n.step, token);
	}
	came_.push_back(n);
}

bool Headers::in_memory(const Name &n) const
{
	if (!held_ || held_->id != n.request)
		return false;
	return n.kind == Kind::request ? held_->bytes != nullptr : n.kind == Kind::token && held_->tokens.count(n.step) > 0;
}

Headers::Bytes Headers::value(const Name &n) const
{
	if (!in_memory(n))
		return nullptr;
	if (n.kind == Kind::request)
		return held_->bytes;
	return std::make_shared<const std::vector<char>>(encode_token(held_->tokens.at(n.step)));
}

// ---- what it says

Headers::Said Headers::said(int32_t requester) const
{
	const auto p = places_.find(requester);
	if (p == places_.end())
		return Said{ { requester, 0 } };
	const RequestMark &m = p->second.written;
	return Said{ m.request, m.n_gen && m.request == p->second.request ? p->second.stored.in_order : -1 };
}

int32_t Headers::after(int32_t last) const
{
	if (const auto o = open_.find(last); o != open_.end() && std::next(o) != open_.end())
		return *std::next(o);
	if (const auto k = open_.count(last) ? computed_.begin() : computed_.upper_bound(last); k != computed_.end())
		return *k;
	return !open_.empty() ? *open_.begin() : !computed_.empty() ? *computed_.begin() : -1;
}

// ---- what its storage has

bool Headers::holds(const Name &n) const
{
	const Place *p = n.kind == Kind::request || n.kind == Kind::token ? latest(n.request) : nullptr;
	return p && (n.kind == Kind::request ? p->n_gen > 0 : p->has(n.step));
}

bool Headers::read(const Name &n, bool step)
{
	if (!holds(n))
		return false;
	if (reading_.insert(n).second)
		store_.log_read(header_log(n.request), n, step);
	return true;
}

bool Headers::read_done(const Name &n, bool ok, const std::vector<char> &bytes)
{
	reading_.erase(n);
	if (!holds(n))
		return true;
	if (ok)
		remember(n, std::make_shared<const std::vector<char>>(bytes));
	return ok;
}

uint64_t Headers::held_bytes() const
{
	if (!held_)
		return 0;
	return (held_->bytes ? held_->bytes->size() : 0) + held_->req.prompt.size() * sizeof(int32_t) + held_->tokens.size() * token_held;
}

}	// namespace protocol
