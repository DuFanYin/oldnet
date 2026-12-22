// Asks kept (Switches::asks_kept): a value is asked of the node that is to make it before any node has it, and that node
// node x makes a value, by its record (Graph::makes; soon: Graph::makes_soon)
// (one not told of the lane's admission yet works from the attempt's start: the ask tells it)
bool Node::makes(int32_t x, const Entry &e, const Name &n, const Lane *l, bool soon) const
{
	if (!layout.is_node(x))
		return false;
	Name m = n;
	if (m.kind == Kind::snapshot)
		m.by = x;
	const int K = l ? l->terms.retention_steps : terms.request.retention_steps;
	auto by = [&](const LaneRecord &r, const Told &told) { return soon ? graph.makes_soon(x, e.self, r, told, K, m) : graph.makes(x, e.self, r, told, K, m); };
	if (!l || n.kind == Kind::rows)	// of no request, or made by the layout alone
		return by(at_start, Told{});
	const LaneRecord *r = fresh_record(x, *l);
	return r && by(*r, l->told);
}

	if (!switches.asks_kept)
				     if (k == 1 && x == own && l && switches.asked_once)
	if (!switches.asks_kept)
	for (int32_t x : graph.candidates(n))
// it is to have a value it lacks: it makes or reads it for who asks, or makes it as it goes on (by its own record)
bool Node::will_have(const Lane &l, const Name &n) const
	return makes_on_demand(l, n) || graph.makes(id, self_, l.rec, l.told, l.terms.retention_steps, n);
}

// an ask for what it lacks is kept: of a lane's request, if it is to have it (will_have); of a shard's weights, while
// the range is read
void Node::keep_ask(Give &g, const Lane *l, const Name &n, int32_t from, const Awaited &w)
{
	if (switches.asks_kept && (!l || will_have(*l, n)))
	Values &values = l ? lanes_[(size_t)l->k].run->values : weights_read;
					values.asked(p->first, now);
		} else
			b = values.get(it->first);
				up.give(a->first, Ask{ *as, a->second.off, a->second.len }, *b, a->second.echo, now, ev.link(a->first));
