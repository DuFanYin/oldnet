#include "protocol/collected_tokens.h"

#include <algorithm>

namespace protocol {

CollectedTokens::CollectedTokens(int n_gen, std::vector<int32_t> have, std::vector<uint64_t> have_at)
	: n_gen_(n_gen), out_(std::move(have)), tok_t(std::move(have_at))
{
	for (size_t t = 0; t < out_.size(); t++)
		toks[(int)t] = out_[t];
}

std::vector<int> CollectedTokens::missing() const
{
	std::vector<int> out;
	for (int t = (int)out_.size(); t < std::min(n_gen_, (int)out_.size() + 8); t++)
		if (!toks.count(t))
			out.push_back(t);
	return out;
}

void CollectedTokens::start(uint64_t t)
{
	tok_last = t;
	if (tok_t.size() != out_.size())
		tok_t.assign(out_.size(), t);
}

CollectedTokens::Came CollectedTokens::came(int k, int32_t tok, uint64_t now)
{
	auto [it, fresh] = toks.try_emplace(k, tok);
	if (!fresh)
		return Came{ false, it->second, out_.size() };
	tok_last = now;
	const size_t from = out_.size();
	while (toks.count((int)out_.size())) {
		out_.push_back(toks[(int)out_.size()]);
		tok_t.push_back(now);
	}
	return Came{ true, tok, from };
}

}	// namespace protocol
