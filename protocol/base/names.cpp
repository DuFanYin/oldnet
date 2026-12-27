#include "protocol/base/names.h"

#include <format>

namespace protocol {

std::string RequestId::str() const { return *this ? std::format("{}/{}", requester, number) : "none"; }

std::string Name::str() const
{
	switch (kind) {
	case Kind::request: return "request";
	case Kind::token: return std::format("Y({})", step);
	case Kind::handed: return std::format("H({},{})", at, step);
	case Kind::part: return std::format("A({},{},{}){}", at, (int)round, step, slice >= 0 ? std::format("/{}", slice) : "");
	case Kind::sum: return std::format("S({},{},{}){}", at, (int)round, step, slice >= 0 ? std::format("/{}", slice) : "");
	case Kind::weights: return std::format("W({},{})", at, step);
	case Kind::rows: return std::format("R({},{})", at, step);
	case Kind::tables: return std::format("T({},{})", at, step);
	}
	return "?";
}

}	// namespace protocol
