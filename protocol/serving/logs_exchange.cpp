#include "protocol/serving/logs_exchange.h"

#include <memory>
#include <optional>
#include <utility>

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

// (one no log holds any more is not read)
void LogsExchange::read(uint64_t now)
{
	reads.next(now, times, terms.link, [&](const Name &n, Class) { return logs.read(n, false, store); });
}

}	// namespace protocol
