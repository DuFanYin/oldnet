#include "protocol/exchange/fetch.h"

#include <format>

namespace protocol {

// ---- the ask of a name

Asked::Lost Asked::looked_at(const Counterpart &own, bool unanswered, uint64_t now)
{
	Lost lost;
	if (lost_at_ != 0 && now >= lost_at_) {
		lost = Lost{ lost_of_, lost_all_ };
		lost_at_ = 0, lost_all_ = false, lost_of_ = -1;
	}
	if (lacked_since_ == 0)
		lacked_since_ = now;
	if (still_)
		pass(word_.of);
	still_ = false;
	own_silent_ = (own_silent_ || unanswered) && own.x == own_;	// (another than before has not been silent)
	own_ = own.x, stands_in_ = own.stands_in;
	return lost;
}

void Asked::turn_over()
{
	passed_.clear();
	named_ = {};
	own_silent_ = false;
}

void Asked::pass(int32_t x)
{
	if (const auto it = std::lower_bound(passed_.begin(), passed_.end(), x); it == passed_.end() || *it != x)
		passed_.insert(it, x);
}

void Asked::unpass(int32_t x)
{
	if (const auto it = std::lower_bound(passed_.begin(), passed_.end(), x); it != passed_.end() && *it == x)
		passed_.erase(it);
}

void Asked::gives(int32_t of)
{
	unpass(of);
	if (word_.of == of) {
		word_.gave = true;
		still_ = false;
	}
}

void Asked::holds(int32_t of, const Life &life)
{
	if (of == to_ || from_ != to_) {
		from_ = of;
		from_life_ = life;
	}
}

// ----

Fetch::~Fetch()
{
	for (const auto &[n, a] : asked_)
		counted(a, -1);
}

// ---- what is wanted

void Fetch::groups_are(size_t n)
{
	for (size_t g = n; g < groups_.size(); g++)
		places_are(g, 0);
	groups_.resize(n);
}

void Fetch::places_are(size_t group, size_t n)
{
	for (size_t i = n; i < groups_[group].size(); i++)
		want(group, i, std::nullopt);
	groups_[group].resize(n);
}

void Fetch::want(size_t group, const std::vector<Want> &ws)
{
	places_are(group, ws.size());
	for (size_t i = 0; i < ws.size(); i++)
		want(group, i, ws[i]);
}

void Fetch::want(size_t group, size_t at, const std::optional<Want> &w)
{
	std::optional<Want> &is = groups_[group][at];
	if (is == w)
		return;
	const Asked::Place p{ (uint32_t)group, (uint32_t)at };
	const bool one = is && w && is->name == w->name;
	if (is && !one)
		wanted_no_more_at(is->name, p);
	is = w;
	if (w && !one)
		wanted_at(w->name, p);
	// Wanted for a higher class than it was asked as: said at once, so that its giver gives it as that class. And
	// an ask that stands is due now: what is wanted of it is not as it was left.
	if (w)
		if (Asked *a = find(w->name); a && ((a->place() == p && w->of < a->of_) || a->until_ != 0))
			asked_at(*a, 0);
}

void Fetch::wanted_at(const Name &n, const Asked::Place &p)
{
	const auto [it, anew] = asked_.try_emplace(n);
	Asked &a = it->second;
	if (anew)
		a.turn_ = by_when_.insert(by_when_.begin(), &a);
	if (const auto at = std::lower_bound(a.places_.begin(), a.places_.end(), p); at == a.places_.end() || *at != p)
		a.places_.insert(at, p);
}

void Fetch::wanted_no_more_at(const Name &n, const Asked::Place &p)
{
	Asked *a = find(n);
	if (!a)	// (its value came whole)
		return;
	std::erase(a->places_, p);
	if (a->places_.empty())
		left_.push_back(n);
	else if (a->until_ != 0)	// (wanted as another place has it)
		asked_at(*a, 0);
}

void Fetch::said()
{
	for (const auto &[n, places] : std::exchange(came_, {}))
		for (const Asked::Place &p : places)
			if (p.group < groups_.size() && p.at < groups_[p.group].size() && groups_[p.group][p.at] && groups_[p.group][p.at]->name == n)
				wanted_at(n, p);
	for (const Name &n : std::exchange(left_, {})) {
		const auto it = asked_.find(n);
		if (it == asked_.end() || !it->second.places_.empty())	// (gone, or wanted at another place since)
			continue;
		goes(it);
		if (coming_.erase(n) > 0 && noted_)
			noted_->push_back(n);
	}
}

void Fetch::say(const std::vector<Want> &ws)
{
		if (a.to == of && (a.taken || (a.left && in_storage(s.name)))) {
	groups_are(1);
	want(0, ws);
	said();
}

std::vector<Want> Fetch::wants() const
{
	std::vector<Want> out;
	for (uint32_t g = 0; g < groups_.size(); g++)
		for (uint32_t i = 0; i < groups_[g].size(); i++)
			if (const std::optional<Want> &w = groups_[g][i])
				if (const Asked *a = find(w->name); a && a->place() == Asked::Place{ g, i })
					out.push_back(*w);
	return out;
}

Asked *Fetch::find(const Name &n)
{
	const auto a = asked_.find(n);
	return a != asked_.end() ? &a->second : nullptr;
}

const Assembly *Fetch::coming(const Name &n) const
{
	const auto c = coming_.find(n);
	return c != coming_.end() ? &c->second : nullptr;
}

bool Fetch::parts_come(const Asked &sum) const
{
	for (const std::optional<Want> &w : groups_[sum.place().group])
		if (w && w->name.kind == Kind::part)
			if (const Asked *a = find(w->name); a && !a->on_its_way())
				return false;
	return true;
}

bool Fetch::asks_as(Class of) const
{
	return std::any_of(asked_.begin(), asked_.end(), [&](const auto &kv) {
		const Asked &a = kv.second;
		return a.no_slot_ ? want(a).of == of : a.to_ >= 0 && a.of_ == of;
	});
}

void Fetch::goes(std::map<Name, Asked>::iterator a)
{
	counted(a->second, -1);
	stood(a->second).erase(a->second.turn_);
	asked_.erase(a);
}

void Fetch::counted(const Asked &a, int by)
{
	if (slots_ && a.to_ >= 0 && a.of_ != Class::step)
		slots_->counts(a.to_, by);
}

// ---- asking

std::vector<Asked *> Fetch::due(const std::vector<int32_t> &heard, uint64_t now, uint64_t again)
{
	for (int32_t x : heard)
		for (auto s = standing_at_.find(x); s != standing_at_.end(); s = standing_at_.find(x))
			asked_at(*s->second, 0);
	while (!standing_.empty() && standing_.begin()->first <= now)
		asked_at(*standing_.begin()->second, 0);
	if (lost_due(now)) {	// those whose missing pieces are lost by now: to be asked now
		lost_next_ = 0;
		for (auto &[n, a] : asked_)
			if (a.lost_at_ != 0 && a.lost_at_ <= now)
				asked_at(a, 0);
			else if (a.lost_at_ != 0)
				lost_next_ = lost_next_ != 0 ? std::min(lost_next_, a.lost_at_) : a.lost_at_;
	}
	std::vector<Asked *> as;
	for (Asked *a : by_when_) {
		if (a->at_ != 0 && now - a->at_ < again)
			break;
		as.push_back(a);
	}
	std::sort(as.begin(), as.end(), [](const Asked *a, const Asked *b) { return a->place() < b->place(); });
	return as;
}

bool Fetch::is_due(const std::vector<Asked *> &as, uint64_t now, uint64_t again) const
{
	std::vector<const Asked *> all;
	std::set<Name> names;
	size_t stand = 0;
	for (uint32_t g = 0; g < groups_.size(); g++)
		for (uint32_t i = 0; i < groups_[g].size(); i++) {
			if (!groups_[g][i] || !names.insert(groups_[g][i]->name).second)
				continue;
			const Asked *a = find(groups_[g][i]->name);
			if (!a || a->place() != Asked::Place{ g, i } || (a->until_ != 0 && a->until_ <= now))	// (one whose time came is to be asked now)
				return false;
			if (a->until_ != 0)
				stand++;
			else if (a->at_ == 0 || now - a->at_ >= again)
				all.push_back(a);
		}
	return names.size() == asked_.size() && std::equal(all.begin(), all.end(), as.begin(), as.end()) && stand == stand_.size();
}

void Fetch::asked_at(Asked &a, uint64_t at)
{
	std::list<Asked *> &of = stood(a);
	a.at_ = at;
	by_when_.splice(at != 0 ? by_when_.end() : by_when_.begin(), of, a.turn_);
}

void Fetch::goes_to(Asked &a, int32_t x, bool taken, Maker maker, uint64_t now)
{
	asked_at(a, now);
	if (maker == Maker::no || x != a.to_)
		a.kept_ = {};
	if (x != a.to_)
		a.word_ = {};
	if (x < 0)
		return;
	a.taken_ = taken, a.maker_ = maker;
	a.last_ = now;
}

std::vector<Ask> Fetch::asks(Asked &a, int32_t x, uint32_t window, const Asked::Lost &lost)
{
	const Want &w = want(a);
	counted(a, -1);
	if (x != a.to_)
		moves(a, x);
	a.to_ = x, a.of_ = w.of;
	counted(a, 1);

	const Assembly *come = coming(w.name);
	const bool lost_here = lost.of >= 0 && lost.of == x, held_only = takes_slot(w);
	std::vector<Ask> out;
	const auto add = [&](uint32_t off, uint32_t len, bool as_lost) { out.push_back(Ask{ w.name, off, len, held_only, w.of, as_lost }); };
	uint32_t from = 0;
	if (come)
		for (const auto &[off, len] : come->gaps(window, from))
			add(off, len, lost_here && lost.all);
	if (out.empty())
		add(from, window, lost_here && lost.all);
	a.off_ = from, a.len_ = window, a.may_give_ = true;
	if (lost_here && !lost.all && come && come->parity) {
		out.clear();
		for (const auto &[off, len] : come->parity_gaps())
			add(off, len, true);
	}
	return out;
}

void Fetch::moves(Asked &a, int32_t x)
{
	const auto place = [&](int32_t of) { return std::lower_bound(a.gone_from_.begin(), a.gone_from_.end(), of); };
	if (a.to_ >= 0 && a.may_give_) {
		if (const auto at = place(a.to_); at == a.gone_from_.end() || *at != a.to_)
			a.gone_from_.insert(at, a.to_);
		copies_.moved++;
		if (const Assembly *c = coming(want(a).name); c && !c->have.empty())
			copies_.owed += pieces_of(std::min(a.len_, c->total - std::min(a.off_, c->total)));
		else {
			a.gone_unsized_++;
			a.gone_len_ = std::max(a.gone_len_, a.len_);
		}
	}
	if (const auto at = place(x); at != a.gone_from_.end() && *at == x)
		a.gone_from_.erase(at);
	a.may_give_ = false;
}

void Fetch::stands(Asked &a, uint64_t until)
{
	if (a.until_ != 0 && a.until_ <= until)
		return;
	std::list<Asked *> &of = stood(a);
	a.until_ = until;
	a.stands_until_ = standing_.emplace(until, &a);
	a.stands_at_ = standing_at_.emplace(a.to_, &a);
	stand_.splice(stand_.end(), of, a.turn_);
}

void Fetch::looked_by(Asked &a, uint64_t by)
{
	if (a.until_ > by)
		stands(a, by);
}

std::list<Asked *> &Fetch::stood(Asked &a)
{
	if (a.until_ == 0)
		return by_when_;
	standing_.erase(a.stands_until_);
	standing_at_.erase(a.stands_at_);
	a.until_ = 0;
	return stand_;
}

// ---- what comes

void Fetch::answered(const Answer &s, int32_t of, const Stamp &at, uint64_t echo, const std::array<uint64_t, classes> &apart)
{
	Asked *asked = find(s.name);
	if (!asked)
		return;
	Asked &a = *asked;
	if (!s.held) {
		if (a.from_ == of)
			a.from_ = -1;
		if (a.to_ == of)	// (it gives the value once it has it only if it keeps the ask)
			a.may_give_ = s.kept;
		if (a.to_ == of && a.taken_) {
			a.pass(of);
			asked_at(a, 0);
		} else if (a.to_ == of) {
			a.kept_ = s.kept ? Asked::Kept{ at.life, echo } : Asked::Kept{};
			if (!s.kept && a.until_ != 0)	// it keeps the ask no more
				asked_at(a, 0);
		}
		return;
	}
	a.holds(of, at.life);
	if (a.until_ != 0)	// (it is asked as of one that holds it)
		asked_at(a, 0);
	if (a.from_ != of)	// (another is asked, and gives)
		return;
	Asked::Word &w = a.word_;
	if (s.reading) {
		w = {};
		a.still_ = false;
		return;
	}
	// this one's word before, of the same line
	const bool one = w.of == of && w.at.life == at.life && w.in == a.of_;
	if (one && at.t < w.at.t + apart[(size_t)a.of_])
		return;
	a.still_ = one && !w.gave && s.ahead >= w.ahead;
	w = Asked::Word{ of, at, a.of_, s.ahead, false };
}

Assembly &Fetch::comes(const Name &n)
{
	const auto [it, first] = coming_.try_emplace(n);
	if (first && noted_)
		noted_->push_back(n);
	return it->second;
}

// A piece counts whichever node it came from: a name's bytes are the same on every node.
Fetch::Took Fetch::take(const Piece &p, int32_t of, const Life &life, uint64_t now, uint64_t span)
{
	const auto it = asked_.find(p.name);
	if (it == asked_.end() || !Assembly::fits(p))
		return {};
	Asked &a = it->second;
	Took took{ .taken = true, .began = !coming_.contains(p.name), .of = a.of_, .whole = {} };
	Assembly &s = comes(p.name);
	const Assembly::Put put = s.put(p);
	if (a.gone_unsized_ != 0) {	// (the value's size is known now)
		copies_.owed += (uint64_t)a.gone_unsized_ * pieces_of(std::min(a.gone_len_, s.total));
		a.gone_unsized_ = 0;
	}
	switch (put) {
	case Assembly::Put::nothing:	// a duplicate, first brought by another node: this node gives all the same
		if (!p.parity && of != a.to_)
			(std::binary_search(a.gone_from_.begin(), a.gone_from_.end(), of) ? copies_.again : copies_.again_other)++;
		a.holds(of, life);
		a.gives(of);
		took.taken = false;
		return took;
	// its run left before it: what is still missing of the run a jitter span from now was lost
	case Assembly::Put::parity_kept:
		a.gives(of);
		lost_by(a, now + span, false, of);
		return took;
	case Assembly::Put::placed: break;
	}
	// the value exists: its ask waits no more for it to be made (what is missing of it is asked for)
	a.kept_ = {};
	// (its ask stood where it was kept, last said up to a poll period ago: what is missing of it is asked for as
	// long after this piece as after an ask)
	if (a.until_ != 0)
		asked_at(a, now);
	a.holds(of, life);
	a.gives(of);
	if (!a.lost_all_ && !s.parity)	// the parity kept made its piece: nothing of its run is missing
		a.lost_at_ = 0;
	if (s.missing == 0) {
		took.whole = std::move(s.bytes);
		coming_.erase(p.name);
		if (noted_)
			noted_->push_back(p.name);
		came_.emplace_back(p.name, std::move(a.places_));
		goes(it);
		return took;
	}
	// (arriving, it is asked for again as long after the last ask as when nothing comes: its giver gives while it
	// is asked.) Half of the window asked has arrived: more is asked at once
	if (s.half_come(a.off_, a.len_))
		asked_at(a, 0);
	return took;
}

void Fetch::lost_by(Asked &a, uint64_t at, bool all, int32_t of)
{
	if (a.lost_at_ != 0 && a.lost_all_)
		return;
	a.lost_at_ = at;
	a.lost_all_ = all;
	a.lost_of_ = of;
	lost_next_ = lost_next_ != 0 ? std::min(lost_next_, at) : at;
}

// ---- asks kept

void Fetch::made_with(const Graph &graph, const Name &n, uint64_t late)
{
	for (auto &[m, a] : asked_)
		if ((a.late_at_ == 0 || a.late_at_ > late) && graph.made_together(n, m)) {
			a.late_at_ = late;
			looked_by(a, late);
		}
}

void Fetch::kept_still(int32_t x, const Life &life, uint64_t at)
{
	for (auto &[n, a] : asked_)
		if (a.to_ == x && a.kept_.at != 0 && a.kept_.life == life)
			a.kept_.at = std::max(a.kept_.at, at);
}

std::optional<std::vector<Name>> Fetch::kept_at(int32_t x, const Life &life) const
{
	std::vector<Name> out;
	for (const auto &[n, a] : asked_) {
		if (a.to_ != x || a.kept_.at == 0)
			continue;
		if (!(a.kept_.life == life) || coming(n))
			return std::nullopt;
		out.push_back(n);
	}
	return out;
}

std::vector<Ask> Fetch::said_again(const Asked &a, uint64_t now)
{
	std::vector<Ask> out;
	for (auto &[n, o] : asked_)
		if (&o != &a && o.to_ == a.to_ && o.kept_.at != 0 && !coming(n)) {
			out.push_back(Ask{ n, o.off_, o.len_, false, o.of_ });
			o.kept_.at = now;
		}
	return out;
}

// ----

uint64_t Fetch::held_bytes() const
{
	uint64_t b = 0;
	for (const auto &[n, c] : coming_)
		b += c.bytes.size() + (c.parity ? c.parity->bytes.size() : 0);
	return b;
}

std::string Fetch::waits(uint64_t now) const
{
	std::string s;
	for (const auto &[n, a] : asked_)
		s += std::format("; asks {} of {} (for {:.3f} s{})", n.str(), a.to_, (double)(now - a.lacked_since_) / 1e9, a.len_ ? std::format(", window {}+{}", a.off_, a.len_) : "");
	for (const auto &[n, c] : coming_)
		if (c.missing)
			s += std::format("; {} {} of {} pieces missing", n.str(), c.missing, c.have.size());
	return s;
}

}	// namespace protocol
