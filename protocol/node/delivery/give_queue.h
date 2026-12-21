// The asks a node gives in turn, what is held of its storage for them bounded (BulkGiving's shard ranges and checkpoints,
// TableRowsGiving's rows; docs/protocol.md, "Giving in turn"): those it cannot give now wait, first come first served,
// each once (by asker and name), and the next goes as soon as one given ends, so that its link up never idles while
// someone waits for what only it holds. The asker is told how long it waits, about (NotGiven::wait_ms, or a checkpoint
// said in flight till then), and neither asks again nor takes the giver for gone meanwhile.
#pragma once
#include <cstddef>
#include <deque>
#include <optional>

#include "protocol/msg.h"
#include "protocol/relay.h"

namespace protocol {

template <class Ask> class GiveQueue {
public:
	struct Waiting {
		ReturnPath from;	// the asker, the way its ask came
		ValueName name;
		Ask ask;
	};
	// the ask of `from` for n waits its turn: how many wait before it (once in: its place kept, the ask the newest)
	size_t put(const ReturnPath &from, const ValueName &n, Ask a)
	{
		for (size_t i = 0; i < q.size(); i++)
			if (q[i].from.src == from.src && q[i].name == n) {
				q[i].from = from;
				q[i].ask = std::move(a);
				return i;
			}
		q.push_back(Waiting{ from, n, std::move(a) });
		return q.size() - 1;
	}
	// the first waiting, taken out
	std::optional<Waiting> take()
	{
		if (q.empty())
			return std::nullopt;
		Waiting w = std::move(q.front());
		q.pop_front();
		return w;
	}
	// where the ask of node src for n waits: how many wait before it (none: it does not wait)
	std::optional<size_t> place(int src, const ValueName &n) const
	{
		for (size_t i = 0; i < q.size(); i++)
			if (q[i].from.src == src && q[i].name == n)
				return i;
		return std::nullopt;
	}
	// the ask of node src for n given otherwise (joining what is given already): it waits no more
	void remove(int src, const ValueName &n)
	{
		if (auto i = place(src, n))
			q.erase(q.begin() + (std::ptrdiff_t)*i);
	}
	const Waiting &front() const { return q.front(); }	// (not empty)
	bool empty() const { return q.empty(); }
	size_t size() const { return q.size(); }
	void clear() { q.clear(); }

private:
	std::deque<Waiting> q;
};

}	// namespace protocol
