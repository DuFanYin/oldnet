#include "protocol/serving/logs_exchange.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/exchange/sources.h"

namespace protocol {

Values::Bytes LogsExchange::to_give(const Name &n, Class of) const
{
	const Values::Bytes whole = reads.held(unsliced(n), of);
	if (!whole || n.slice < 0)
		return whole;
	std::optional<std::vector<char>> cut = graph.cut(n, *whole);
	if (!cut)
		return nullptr;
	return Values::Bytes(new const std::vector<char>(std::move(*cut)), [whole](const std::vector<char> *b) { delete b; });
}

void LogsExchange::say_wants(const Sources &src, const std::vector<Peers::Changed> &)
{
	std::erase_if(more, [&](const auto &m) { return !headers.lacks(m.second.said); });
	std::vector<Want> wants;
	for (const auto &[requester, m] : more) {
		if (!src.peers.ev.answering_entry(m.x, src.now))	// (until another says so)
			continue;
		const auto want = [&](const Name &n) {
			if (headers.holds(n) || (lane && lane->asked.count(n)))
				return;
			Want &w = wants.emplace_back(Want{ n, m.x });
			w.holds_up = HoldsUp::not_yet;
			w.of = Class::bulk;
			w.said = true;
		};
		const RequestId &r = m.said.request;
		want(request_name(r));
		if (headers.holds(request_name(r)))	// (its tokens have no place before)
			for (int32_t i = 0, from = headers.lacks_from(r); i < m.said.tokens - headers.tokens(r) && (int)wants.size() < names_at_once; i++)
				want(token_name(r, from + i));
	}
	in.say(wants);
}

// (one no log and no header holds any more is not read)
void LogsExchange::read(uint64_t now)
{
	reads.next(now, times, terms.link, [&](const Name &n, Class) { return logs.read(n, false, store) || headers.read(n, false); });
}

}	// namespace protocol
