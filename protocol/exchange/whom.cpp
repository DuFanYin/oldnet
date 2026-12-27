#include "protocol/exchange/whom.h"

namespace protocol {

Whom who_gives(const Holders &holders, const Want &w, const Asked &a, const Slots &slots, uint64_t now)
{
	if (w.said) {
		const bool there = !a.is_passed(w.hint) && holders.there(w.hint, now);
		return Whom{ there ? w.hint : -1, there };
	}
	const bool word = holders.gives_by_word(w, a, slots, now);
	if (word && a.from() == a.to())
		return Whom{ a.from(), true };
	for (int32_t x : { a.to(), a.own() })
		if (holders.gives(x, w, a, slots, now))
			return Whom{ x, true };
	if (const int32_t x = holders.holder(w, a, slots, now); x >= 0)
		return Whom{ x, true };
	holders.check_none_gives(w, a, slots, now);
	return word ? Whom{ a.from(), true } : Whom{};
}

}	// namespace protocol
