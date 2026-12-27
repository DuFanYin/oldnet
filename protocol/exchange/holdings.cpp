#include "protocol/exchange/holdings.h"

#include <memory>
#include <utility>
#include <vector>

namespace protocol {

Values::Bytes run_gives(const Lane &lane, const Headers &headers, const Name &n)
{
	if (!lane.run)
		return nullptr;
	if (Values::Bytes b = headers.value(n))
		return b;
	if (Values::Bytes b = lane.run->values.share(n))
		return b;
	if (std::optional<std::vector<char>> cut = lane.slice_held(n))
		return std::make_shared<const std::vector<char>>(std::move(*cut));
	return nullptr;
}

Values::Bytes log_gives(const Reads &reads, const Graph &graph, const Name &n, Class of)
{
	const Values::Bytes whole = reads.held(unsliced(n), of);
	if (!whole || n.slice < 0)
		return whole;
	std::optional<std::vector<char>> cut = graph.cut(n, *whole);
	if (!cut)
		return nullptr;
	return Values::Bytes(new const std::vector<char>(std::move(*cut)), [whole](const std::vector<char> *b) { delete b; });
}

bool log_stores(const Logs &logs, const Headers &headers, const Name &n) { return logs.holder(unsliced(n)) != nullptr || headers.holds(n); }

std::optional<Holding> holding_of(const Name &n, const Lane &lane, const Headers &headers, const Logs &logs, const Reads &log_reads)
{
	if (!n.request)
		return in_storage(n) ? std::optional(Holding::weights) : std::nullopt;
	const bool runs = lane.run && lane.request == n.request;
	if ((!runs || !run_gives(lane, headers, n)) && (log_reads.held(unsliced(n)) || log_stores(logs, headers, n)))
		return Holding::logs;
	return runs ? std::optional(Holding::run) : std::nullopt;
}

bool takes(Holding h, const Name &n, const Lane &lane, const Headers &headers)
{
	switch (h) {
	case Holding::weights: return !n.request;
	case Holding::logs: return (n.kind == Kind::token || n.kind == Kind::request) && !headers.holds(n);
	case Holding::run: return n.request && lane.run && lane.request == n.request && !lane.held(n) && !headers.holds(n);
	}
	return false;
}

}	// namespace protocol
