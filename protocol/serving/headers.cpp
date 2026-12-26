#include "protocol/serving/headers.h"

#include <algorithm>
#include <iterator>
#include <utility>

#include "protocol/base/bytes.h"
#include "protocol/transport/datagram.h"

namespace protocol {

namespace {

bool same_but_top(const RequestMark &a, const RequestMark &b) { return a.request == b.request && a.epoch == b.epoch && a.ended == b.ended; }

}	// namespace

bool Headers::Place::has(int32_t step) const
{
	return n_gen > 0 && step >= first && (step < first + in_order || std::binary_search(ahead.begin(), ahead.end(), step));
}

bool Headers::Place::take(int32_t step)
{
	if (step < first || step >= first + n_gen || has(step))
		return false;
	ahead.insert(std::upper_bound(ahead.begin(), ahead.end(), step), step);
	auto next = ahead.begin();
	for (; next != ahead.end() && *next == first + in_order; ++next)
		in_order++;
	ahead.erase(ahead.begin(), next);
	return true;
}

const Headers::Place *Headers::live(const RequestId &r) const
{
	const auto p = places_.find(r.requester);
	return p != places_.end() && p->second.request == r && !p->second.ended ? &p->second : nullptr;
}

bool Headers::ended(const RequestId &r) const
{
	const auto p = places_.find(r.requester);
	return p != places_.end() && (r.number < p->second.request.number || (r == p->second.request && p->second.ended));
}

// ---- what it is made of

// A node has heard: of r, its row's epoch (0: none said) or that it ended. The one join there is. What ended by it, r or
// the request before it, goes: from memory now, from the storage once the mark that says so is put before
void Headers::take(const RequestId &r, uint32_t epoch, bool ended)
{
	if (!r || !r.number)
		return;
	Place &p = places_.try_emplace(r.requester, r.requester).first->second;
	if (r.number < p.request.number || (r == p.request && p.ended))
		return;
	const RequestId before = p.request;
	const bool later = r.number > before.number, goes = later || ended, was_here = p.n_gen > 0;
	p.epoch = ended ? 0 : later || !p.epoch ? epoch : epoch ? std::min(p.epoch, epoch) : p.epoch;
	p.request = r;
	p.ended = ended;
	if (goes) {
		p.first = p.n_gen = p.in_order = p.unwritten = 0;
		p.ahead.clear();
		open_.erase(r.requester);
		computed_.erase(r.requester);
		if (held_ && held_->id == before)
			held_.reset();
	}
	if (p.epoch && !computed_.count(r.requester))
		open_.insert(r.requester);
	note(r.requester);
	if (goes && was_here) {
		store_.log_drop(header_log(before));
		logs_.over(before, store_);
		losses_++;
	}
}

// What is written of a requester: that its requests through one ended; or a row, once the request itself is here. In
// this order: the request itself (put), then the mark that says the row; the mark that says it ended, then its
// header and logs go (take). So whenever the process stops, a row in the storage has the request itself there, and what
// has gone ended
void Headers::note(int32_t requester)
{
	Place &p = places_.at(requester);
	const bool row = p.epoch && p.n_gen;
	RequestMark m{ p.request, row ? p.epoch : 0, !row, top_, row ? p.first : 0, row ? p.n_gen : 0 };
	if (!row && !p.ended)
		m.request.number--;
	if (same_but_top(m, p.put))
		return;
	p.put = m;
	store_.mark_put(m);
	put_top_ = top_;
}

// the greatest epoch alone, if no mark put since it grew says it
void Headers::note_top()
{
	if (top_ == put_top_)
		return;
	store_.mark_put(RequestMark{ {}, 0, false, top_, 0, 0 });
	put_top_ = top_;
}

void Headers::hear(std::span<const Said> said, uint32_t top)
{
	top_ = std::max(top_, top);
	for (const Said &s : said)
		top_ = std::max(top_, s.epoch);
	for (const Said &s : said)
		take(s.request, s.epoch, s.ended);
	note_top();
}

void Headers::hear_requester(const RequestId &r, bool ended) { take(r, 0, ended); }

uint32_t Headers::give(const RequestId &r)
{
	Place *p = live(r);
	if (!p || !p->n_gen || p->epoch)
		return 0;
	p->epoch = ++top_;
	note(r.requester);
	return p->epoch;
}

bool Headers::put(const Name &n, std::vector<char> &&bytes)
{
	Place *p = live(n.request);
	const Bytes b = std::make_shared<const std::vector<char>>(std::move(bytes));
	if (!p || !(n.kind == Kind::request ? take_request(*p, *b) : n.kind == Kind::token && b->size() == sizeof(int32_t) && p->epoch && p->take(n.step)))
		return false;
	store_.log_put(header_log(n.request), n, b);
	remember(n, b);
	if (n.kind == Kind::request)
		note(n.request.requester);
	else
		p->unwritten++;
	return true;
}

// the request itself is here: its tokens have their places
bool Headers::take_request(Place &p, const std::vector<char> &bytes)
{
	Request q;
	if (p.n_gen || !decode_request(bytes, q) || q.id != p.request || !fits((int)q.prompt.size(), q.chunk_len, q.n_gen, n_ctx_))
		return false;
	p.first = RequestSteps((int)q.prompt.size(), q.chunk_len, q.n_gen).M() - 1;
	p.n_gen = q.n_gen;
	open_.insert(p.request.requester);
	return true;
}

bool Headers::wrote(const LogId &id, const Name &n)
{
	Place *p = of_header(id) && n.kind == Kind::token ? live(id.request) : nullptr;
	if (!p)
		return false;
	p->unwritten--;
	return complete(id.request.requester);
}

// every token is in the header, written: the logs were for making them
bool Headers::complete(int32_t requester)
{
	const Place &p = places_.at(requester);
	if (!p.n_gen || p.in_order < p.n_gen || p.unwritten)
		return false;
	open_.erase(requester);
	computed_.insert(requester);
	logs_.over(p.request, store_);
	return true;
}

void Headers::wrote(const RequestMark &m)
{
	said_top_ = std::max(said_top_, m.top);
	const auto i = places_.find(m.request.requester);
	if (i == places_.end())	// (of the greatest epoch alone)
		return;
	Place &p = i->second;
	p.written = m;
	if (!std::exchange(p.news, true))
		news_.push_back(m.request.requester);
}

// The marks say which requests are not ended here, and what each header is for; the names in a header, which tokens it
// has. Whatever else the storage holds, a header or a log, was being let go of, or is of a mark not written. A row whose
// header has not the request itself has it still to come: that is what is said of it from now on
void Headers::found(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored)
{
	for (const RequestMark &m : marks) {
		top_ = std::max({ top_, m.top, m.epoch });
		if (!m.request)
			continue;
		Place &p = places_.try_emplace(m.request.requester, m.request.requester).first->second;
		p.request = m.request;
		p.epoch = m.epoch;
		p.ended = m.ended;
		p.put = p.written = m;
		if (!m.ended)
			open_.insert(m.request.requester);
	}
	put_top_ = said_top_ = top_;
	for (const StoredLog &l : stored) {
		if (!of_header(l.id))
			continue;
		Place *p = live(l.id.request);
		if (!p || std::find(l.names.begin(), l.names.end(), request_name(l.id.request)) == l.names.end()) {
			store_.log_drop(l.id);
			continue;
		}
		p->first = p->put.first;
		p->n_gen = p->put.n_gen;
		for (const Name &n : l.names)
			if (n.kind == Kind::token)
				p->take(n.step);
		complete(l.id.request.requester);
	}
	for (int32_t q : open_)
		if (Place &p = places_.at(q); !p.n_gen) {
			note(q);
			p.written = p.put;
		}
	std::set<RequestId> over;
	for (const auto &[id, log] : logs_.all())
		if (!live(id.request) || !open_.count(id.request.requester))
			over.insert(id.request);
	for (const RequestId &r : over)
		logs_.over(r, store_);
}

// ---- what the node decides by

std::vector<Admission> Headers::queued() const
{
	std::vector<Admission> out;
	for (int32_t q : open_)
		if (const Place &p = places_.at(q); p.epoch && p.n_gen && p.in_order < p.n_gen)
			out.push_back(Admission{ p.epoch, p.request });
	std::sort(out.begin(), out.end());
	return out;
}

std::optional<Admission> Headers::first() const
{
	const std::vector<Admission> q = queued();
	return q.empty() ? std::nullopt : std::optional(q.front());
}

std::vector<RequestId> Headers::lacking() const
{
	std::vector<RequestId> out;
	for (int32_t q : open_)
		if (const Place &p = places_.at(q); !p.n_gen)
			out.push_back(p.request);
	return out;
}

bool Headers::wants(const RequestId &r) const
{
	const Place *p = live(r);
	return p && !p->epoch && !p->n_gen;
}

int32_t Headers::tokens(const RequestId &r) const
{
	const Place *p = live(r);
	return p ? p->in_order : 0;
}

int32_t Headers::lacks_from(const RequestId &r) const
{
	const Place *p = live(r);
	return p && p->n_gen ? p->first + p->in_order : 0;
}

bool Headers::lacks(const Said &s) const
{
	const Place *p = live(s.request);
	return p && !s.ended && (!p->n_gen || s.tokens > p->in_order);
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
	const Place *p = live(*r);
	if (!p || !p->n_gen)	// (it comes: put)
		return;
	read(request_name(*r), true);
	for (int32_t i = p->first; i < p->first + p->in_order; i++)
		read(token_name(*r, i), true);
	for (int32_t i : p->ahead)
		read(token_name(*r, i), true);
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
	} else
		held_->tokens.emplace(n.step, int_at(*bytes, 0));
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
	std::vector<char> b;
	put_int(b, held_->tokens.at(n.step));
	return std::make_shared<const std::vector<char>>(std::move(b));
}

// ---- what it says

Headers::Said Headers::said(int32_t requester) const
{
	const auto p = places_.find(requester);
	const RequestMark m = p != places_.end() ? p->second.written : Place(requester).written;
	return Said{ m.request, m.epoch, m.ended, m.ended ? 0 : tokens(m.request) };
}

int32_t Headers::news()
{
	if (news_.empty())
		return -1;
	const int32_t q = news_.front();
	news_.pop_front();
	places_.at(q).news = false;
	return q;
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
	const Place *p = n.kind == Kind::request || n.kind == Kind::token ? live(n.request) : nullptr;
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
