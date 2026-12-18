#include "protocol/collected_tokens.h"

#include <algorithm>

namespace protocol {

CollectedTokens::CollectedTokens(int n_gen, std::vector<int32_t> have, std::vector<uint64_t> have_at)
	: n_gen_(n_gen), out_(std::move(have)), came_at_(std::move(have_at))
{
	for (size_t t = 0; t < out_.size(); t++)
		out_of_order[(int)t] = out_[t];
}

std::vector<int> CollectedTokens::missing() const
{
	std::vector<int> out;
	for (int t = (int)out_.size(); t < std::min(n_gen_, (int)out_.size() + 8); t++)
		if (!out_of_order.count(t))
			out.push_back(t);
	return out;
}

void CollectedTokens::start(uint64_t t)
{
	last_came_ = t;
	if (came_at_.size() != out_.size())
		came_at_.assign(out_.size(), t);
}

CollectedTokens::Came CollectedTokens::came(int k, int32_t tok, uint64_t now)
{
	auto [it, fresh] = out_of_order.try_emplace(k, tok);
	if (!fresh)
		return Came{ false, it->second, out_.size() };
	last_came_ = now;
	const size_t from = out_.size();
	while (out_of_order.count((int)out_.size())) {
		out_.push_back(out_of_order[(int)out_.size()]);
		came_at_.push_back(now);
	}
	return Came{ true, tok, from };
}

}	// namespace protocol
