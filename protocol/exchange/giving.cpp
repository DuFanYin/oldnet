#include "protocol/exchange/giving.h"

#include <algorithm>
#include <format>
#include <map>
#include <memory>

namespace protocol {

Giver::Giver(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, const Placement &placement, Uplink &up, const Lane &lane,
	     Headers &headers, Logs &logs, const Residence &res, NodeStorage &store, Changes &changes)
	: env_(env), switches_(switches), verify_(verify), ev_(ev), placement_(placement), up_(up), lane_(lane), headers_(headers), logs_(logs), res_(res), store_(store),
	  give_{ Give(Give::Most{ Give::stored_most(env.terms, env.times), 0 }), Give(Give::Most{ Give::stored_most(env.terms, env.times), 0 }),
		 Give(Give::Most{ Give::stored_most(env.terms, env.times), Give::to_make_most(env.layout, env.terms) }) },
	  weight_reads_(env.terms.range_bytes, changes.read_weights), log_reads_(env.terms.range_bytes, changes.read_logs)
{
}

// ---- where a value is here

Values::Bytes Giver::to_give(Holding c, const Name &n, Class of) const
{
	switch (c) {
	case Holding::weights: return weight_reads_.held(n, of);
	case Holding::logs: return log_gives(log_reads_, env_.graph, n, of);
	case Holding::run: return run_gives(lane_, headers_, n);
	}
	return nullptr;
}

bool Giver::stores(Holding c, const Name &n) const
{
	switch (c) {
	case Holding::weights: return res_.holds(n);
	case Holding::logs: return log_stores(logs_, headers_, n);
	case Holding::run: return jobs_ && jobs_->way(n) == Jobs::Way::read;
	}
	return false;
}

// Whether the holding is to have a value it lacks. The run: it reads or makes the value for an asker, or makes it as it
// goes on, by what the node says of itself and by its lane's record. The other holdings have what their storage holds.
bool Giver::will_have(Holding c, const Self &self, const Name &n) const
{
	if (c != Holding::run)
		return stores(c, n);
	return jobs_ && (jobs_->way(n) != Jobs::Way::none || env_.graph.makes(env_.id, self, lane_.rec, n));
}

Give::WillHave Giver::will_have_by(Holding c, const Self &self) const
{
	Give::WillHave w{};
	switch (c) {
	case Holding::weights: w.stored = res_.stored_changes; break;
	case Holding::logs: w.stored = logs_.losses() + headers_.losses(); break;
	case Holding::run: return Give::WillHave{ self.shard, self.loaded, lane_.head() != nullptr, lane_.rec, 0, placement_.changes() };
	}
	return w;
}

void Giver::gave(Holding c, const Name &n, int32_t from, Class of, uint64_t now)
{
	switch (c) {
	case Holding::weights: weight_reads_.gave(n, of, now); break;
	case Holding::logs: log_reads_.gave(unsliced(n), of, now); break;
	case Holding::run:	// (it was asked for now: kept while it is)
		if (jobs_)
			jobs_->asked(n, from, now);
		break;
	}
}

void Giver::make_for(Holding c, const Name &n, int32_t from, Class of, uint64_t now)
{
	switch (c) {
	case Holding::weights: weight_reads_.ask(n, of, now); break;
	case Holding::logs: log_reads_.ask(unsliced(n), of, now); break;
	case Holding::run:
		if (jobs_)
			jobs_->asked(n, from, now);
		break;
	}
}

// ---- a datagram's asks

Giver::Said Giver::answer(const Datagram &d, const Self &self, uint64_t now)
{
	Said out;
	if (d.as_before) {
		AsBefore kept;
		for (const Give &g : give_) {
			const AsBefore of = g.as_before(d.from);
			kept.count += of.count;
			kept.digest ^= of.digest;
		}
		out.as_before = AsBefore::Answer{ kept == *d.as_before, d.as_before->digest };
		if (out.as_before->same)
			for (Holding c : { Holding::weights, Holding::logs, Holding::run })
				as_before(c, d.from, self, now);
	}
	std::vector<Answer> &said = out.answers;
	for (const Ask &a : d.asks) {
		Answer s{ a.name };
		if (const std::optional<Holding> c = holding_of(a.name, lane_, headers_, logs_, log_reads_))
			s = answer(*c, a, d.from, self, now);
		if (said.empty() || said.back().name != a.name)
			said.push_back(s);
		else if (s.held)
			said.back() = said.back().held && !said.back().reading && (s.reading || said.back().ahead <= s.ahead) ? said.back() : s;
		else if (!said.back().held)
			said.back().kept = said.back().kept || s.kept;
	}
	return out;
}

// Answers one ask. The value is held in memory: it is given, behind what waits ahead of it in its class. It is in the
// storage (stores): the answer says it is there, behind what waits ahead of it; it is read in its turn (make_for), and
// the ask is kept, with its position on the uplink from now whenever the value is read, so that what is asked later
// comes behind it. Else it is not held: what the run makes for askers is begun (make_for), and where asks are kept
// (Switches::asks_kept) the ask is kept if the value is to be had, and the answer says so; it is no less not held for
// that. An ask only for a value held now (Ask::ready) has nothing kept of it and nothing made for it, except from what
// its storage holds.
//
// When the quota of kept asks is full (Give::keep): a value in the storage is said to be there all the same, behind all
// that waits; the ask has no position, and nothing is read for it: its asker repeats it, or goes to another node. The
// asks that have a position want only so much, so there is room in the end. For a value to be made, the answer does not
// say the ask is kept.
Answer Giver::answer(Holding c, const Ask &a, int32_t from, const Self &self, uint64_t now)
{
	Give &g = give_[(size_t)c];
	if (const Values::Bytes b = to_give(c, a.name, a.of)) {
		const uint32_t ahead = give(c, from, a, b, now, a.of, now);
		return ahead > 0 && up_.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, ahead };
	}
	if (!stores(c, a.name)) {
		if (a.ready)
			return Answer{ a.name };
		make_for(c, a.name, from, a.of, now);
		up_.let_go(from, a.name);	// (it was in the storage as it was asked before)
		const bool kept = switches_.asks_kept && will_have(c, self, a.name) && g.keep(a.name, from, { a.off, a.len }, now, a.of, false);
		return Answer{ a.name, false, 0, false, kept };
	}
	if (!g.keep(a.name, from, { a.off, a.len }, now, a.of, true))
		// (to be gone from, if that goes down no more)
		return Answer{ a.name, true, std::max(up_.waiting(a.of), 1u) };
	make_for(c, a.name, from, a.of, now);
	up_.asked(from, a, a.of, now);
	return up_.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, up_.ahead(from, a.name) };
}

uint32_t Giver::give(Holding c, int32_t to, const Ask &a, const Values::Bytes &b, uint64_t at, Class of, uint64_t now)
{
	gave(c, a.name, to, of, now);
	return up_.give(to, a, b, at, ev_.link(to), of);
}

// The asks `from` left with a holding for what it is to make were said again all at once, as before (AsBefore): each
// counts as said again as it was last said, and all that is done for an ask said by name is done for it (answer). So
// what is made for it on demand stays asked for, and the ask is kept on from now.
void Giver::as_before(Holding c, int32_t from, const Self &self, uint64_t now)
{
	const Give &g = give_[(size_t)c];
	std::vector<Ask> said;
	for (auto [l, end] = g.left.equal_range(from); l != end; ++l) {
		const Awaited &w = g.awaited.at(l->second).at(from);
		for (const Awaited::Run &r : w.runs)
			said.push_back(Ask{ l->second, r.off, r.len, false, w.of });
	}
	for (const Ask &a : said)
		answer(c, a, from, self, now);
}

void Giver::let_go(int32_t from, const RequestId &r)
{
	for (Give &g : give_)
		g.drop(
			from, [&](const Name &n) { return n.request == r && n.kind != Kind::request && n.kind != Kind::token; }, [&](const Name &n) { up_.let_go(from, n); });
}

void Giver::run_changed(Jobs *jobs)
{
	for (const auto &[n, by] : asks(Holding::run).awaited)
		for (const auto &[from, w] : by)
			up_.let_go(from, n);
	give_[(size_t)Holding::run].clear();
	jobs_ = jobs;
}

// A kept ask stays as it was left until something it depends on changes. So each call examines only the asks whose
// value came to be held (held_changed; for a slice, also the whole it is cut from); and all of them when what the
// holding is to have may have changed (Give::WillHave), when the request or a token came (held by the request and the
// step alone), or when the earliest may have waited as long as an ask is kept (Give::kept_since).
//
// When an ask is dropped because the value is to be had no more, its asker is told at once, by what the node says of
// itself: the forecast the ask was left on is over (a node takes an all-reduce's sum from another and makes its own
// part no more). The asker, which would otherwise look for a holder at one candidate per poll period, asks at once for
// what the record says the node holds.
std::set<int32_t> Giver::kept(Holding c, const std::vector<Name> &held_changed, const Self &self, uint64_t now)
{
	Give &g = give_[(size_t)c];
	const Give &has = g;
	const Timing &times = env_.times;
	std::set<int32_t> no_more;	// the askers of asks dropped as to be had no more
	// What becomes of the asks kept for a name, asker by asker: given or dropped (true: it is kept no more), or
	// left. dry: only whether it would be given or dropped
	const auto goes_of = [&](const Name &n, bool dry) {
		// (by class, what it holds for its askers, once looked for)
		return [&, dry, will = will_have(c, self, n), of = std::array<std::optional<Values::Bytes>, classes>{}](int32_t from, const Awaited &w) mutable {
			std::optional<Values::Bytes> &held = of[(size_t)w.of];
			if (!held)
				held = to_give(c, n, w.of);
			const Values::Bytes &b = *held;
			const bool keep = b || will;
			if (!(b || !keep || now - w.at > times.asks_kept_for()))
				return false;
			if (dry)
				return true;
			if (b && !(w.stored && now - w.at > times.said_still(ev_.link(from))))
				// (judged by when it came, however late it is given)
				for (const Awaited::Run &r : w.runs)
					give(c, from, Ask{ n, r.off, r.len }, b, w.at, w.of, now);
			else {
				up_.let_go(from, n);
				if (!keep)
					no_more.insert(from);
			}
			return true;
		};
	};
	const Give::WillHave will = will_have_by(c, self);
	const bool all = has.all_due(will, now, times.asks_kept_for()) ||
			 std::any_of(held_changed.begin(), held_changed.end(), [](const Name &n) { return n.kind == Kind::request || n.kind == Kind::token; });
	if (all) {
		g.settle_all(will, [&](const Name &n) { return goes_of(n, false); });
		return no_more;
	}
	if (has.awaited.empty())
		return no_more;
	std::set<Name> names;	// those asked for, in the order of the names, as all of them are looked at
	for (const Name &n : held_changed) {
		if (has.awaited.count(n))
			names.insert(n);
		// (and its slices that are: Name's order has them by the slice)
		if (n.slice < 0 && (n.kind == Kind::part || n.kind == Kind::sum))
			for (auto it = has.awaited.lower_bound(slice_name(n, 0)); it != has.awaited.end() && it->first.at == n.at && it->first.slice >= 0;) {
				const Name one = slice_name(n, it->first.slice);
				if (it->first == one)
					names.insert(one);
				it = has.awaited.lower_bound(it->first < one ? one : slice_name(n, one.slice + 1));
			}
	}
	for (const Name &n : names)
		g.settle(n, goes_of(n, false));
	const Name *missed = nullptr;
	verify_.check(
		[&] {
			missed = has.first_to_go([&](const Name &n) { return goes_of(n, true); });
			return !missed;
		},
		[&] { return std::format("an ask it kept for {} was to be looked at", missed->str()); });
	return no_more;
}

// ---- what is read of the storage for others, a few at once (Reads)

// Of the logs and headers: one no log and no header holds any more is not read. Of the weights and tables: what is
// only one more copy for who asks has a room of its own, and is read when no other waits to be, so that it keeps no
// range from being read for those on its shard while its pieces wait behind all else on the link up
void Giver::read(uint64_t now)
{
	log_reads_.next(now, env_.times, env_.terms.link, [&](const Name &n, Class) { return logs_.read(n, false, store_) || headers_.read(n, false); });
	weight_reads_.next(now, env_.times, env_.terms.link, [&](const Name &n, Class) {
		const uint64_t range = env_.terms.range_bytes, off = (uint64_t)n.step * range, total = env_.graph.stored_bytes(n);
		if (!res_.holds(n) || off >= total)
			return false;
		store_.range_read(n, off, (size_t)std::min(range, total - off));
		return true;
	});
}

void Giver::weights_read(const Name &range, bool ok, std::vector<char> &&data, uint64_t now)
{
	if (ok)
		weight_reads_.came(range, std::make_shared<const std::vector<char>>(std::move(data)), now);
	else
		weight_reads_.failed(range);
}

void Giver::log_read(const Name &n, bool ok, std::vector<char> &&data, uint64_t now)
{
	if (ok)
		log_reads_.came(n, std::make_shared<const std::vector<char>>(std::move(data)), now);
	else
		log_reads_.failed(n);
}

}	// namespace protocol
