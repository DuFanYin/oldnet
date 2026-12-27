#include "protocol/serving/told.h"

namespace protocol {

void Told::tick(uint64_t now, uint64_t poll)
{
	if (news_ >= 0 && now - news_at_ < poll)
		return;
	news_ = -1;
	if (!queue_.empty()) {
		news_ = queue_.front();
		queue_.pop_front();
	}
	news_at_ = now;
}

int32_t Told::turn(int32_t to, bool known, int32_t mine, const Headers &headers)
{
	if (news_ >= 0 && news_ != mine)
		return news_;
	int32_t turn = headers.after(known ? spoke_[(size_t)to] : -1);
	if (turn == mine)
		turn = headers.after(turn);
	if (known)
		spoke_[(size_t)to] = turn;
	return turn;
}

Told::Says Told::says(int32_t to, const std::optional<Theirs> &theirs, int32_t mine, const Headers &headers)
{
	Says s;
	const auto say = [&](int32_t requester) {
		if (requester < 0 || std::any_of(s.requests.begin(), s.requests.end(), [&](const Headers::Said &x) { return x.request.requester == requester; }))
			return false;
		s.requests.push_back(headers.said(requester));
		return true;
	};
	if ((size_t)to >= spoke_.size()) {
		say(to);
		s.next = heard_node_ ? headers.next() : 0;
		return s;
	}
	s.next = headers.next();
	say(turn(to, theirs.has_value(), mine, headers));
	say(mine);
	if (theirs && !say(theirs->computes))
		say(theirs->turn);
	return s;
}

}	// namespace protocol
