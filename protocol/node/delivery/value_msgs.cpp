// A value's messages and where they went (value_msgs.h).
#include "protocol/node/delivery/value_msgs.h"



namespace protocol {

Msg value_msg(const NodeRequest &c, const ValueName &n, const Value &v, const NodeContext &node, const Transport &transport)
{
	Msg m;
	m.h = value_msg_header(c, n, v, node, transport);
	m.data = v.data;
	return m;
}

MsgHeader value_msg_header(const NodeRequest &c, const ValueName &n, const Value &v, const NodeContext &node,
			   const Transport &transport)
{
	const uint64_t now = node.now();
	Msg m = transport.msg(MsgKind::value, c.id, c.attempt, c.coordinators.age(now));
	ValueHeader h;
	h.name = n;
	h.step = ValueStep{ v.pos, v.T, v.final, v.again };
	h.last_stage_step = c.peers.last_stage_progress(c.attempt);	// how far the last stage is in this attempt, as the sender knows
	// how far this node is in that step, of its stage's all-reduces (not of the head's partial sum of a node of another
	// stage: made of the last stage's input, in no step of its own)
	if (node.roles().of_step_here(n) && c.computing.on() && c.computing.step() == n.step)
		h.allreduces_done = c.computing.allreduces_done();
	encode(m.h, h);
	return m.h;
}

Msg token_msg(const NodeRequest &c, int32_t step, const HeldToken &t, const NodeContext &node, const Transport &transport)
{
	const uint64_t now = node.now();
	Msg m = transport.msg(MsgKind::value, c.id, c.attempt, c.coordinators.age(now));
	ValueHeader h;
	h.name = ValueName{ v_token, 0, 0, step };
	h.made_in_attempt = t.made && t.made == c.attempt;
	encode(m.h, h);
	m.data = pack_token(t.token);
	return m;
}

}	// namespace protocol
