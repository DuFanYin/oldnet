// A value's messages (value_msgs.cpp): the message a value goes in from this node, pushed or given in answer to a pull
// (value_msg, value_msg_header, token_msg). Answering a pull (PullServing) and pushing (Pushing) both send values so;
// pushing is over the core, and reads these as the core's.
#pragma once
#include <cstdint>

#include "protocol/msg.h"
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/membership/node_context.h"

namespace protocol {

// a value's message and a token's, from this node; a value's header alone (its bytes are v's, sent in place)
Msg value_msg(const NodeRequest &c, const ValueName &n, const Value &v, const NodeContext &node, const Transport &transport);
MsgHeader value_msg_header(const NodeRequest &c, const ValueName &n, const Value &v, const NodeContext &node,
			   const Transport &transport);
Msg token_msg(const NodeRequest &c, int32_t step, const HeldToken &t, const NodeContext &node, const Transport &transport);

}	// namespace protocol
