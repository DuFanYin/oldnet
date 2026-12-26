#include "protocol/serving/logs_exchange.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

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

void LogsExchange::say_wants(const Sources &, const std::vector<Peers::Changed> &)
{
	std::vector<Want> wants;
	if (headers.holds(request_name(more.request)))	// (its tokens have no place before the request itself is here)
		for (int32_t i = headers.lacks_from(more.request); i < more.to && (int)wants.size() < tokens_at_once; i++)
			if (const Name n = token_name(more.request, i); !headers.holds(n) && !(lane && lane->asked.count(n))) {
				Want &w = wants.emplace_back(Want{ n, more.x });
				w.holds_up = HoldsUp::not_yet;
				w.of = Class::bulk;
				w.said = true;
			}
	in.say(wants);
}

// (one no log and no header holds any more is not read)
void LogsExchange::read(uint64_t now)
{
	reads.next(now, times, terms.link, [&](const Name &n, Class) { return logs.read(n, false, store) || headers.read(n, false); });
}

}	// namespace protocol
