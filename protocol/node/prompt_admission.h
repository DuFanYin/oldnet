// How many requests a node of stage 0 has in their prompt at once (PromptAdmission, Settings::prompts_at_once): whether
// a request's step 0 may start, and which request to give back to make room (prompt_admission.cpp tells how). It holds
// nothing of its own: it reads the node's requests.
#pragma once
#include <cstdint>
#include <map>
#include <optional>

#include "protocol/layout.h"
#include "protocol/node/directory.h"
#include "protocol/node/node_request.h"
#include "protocol/settings.h"

namespace protocol {

class PromptAdmission {
public:
	PromptAdmission(const std::map<uint32_t, NodeRequest> &requests_, const Settings &set_, const Layout &lay_,
			const Directory &directory_)
		: requests(requests_), set(set_), lay(lay_), directory(directory_)
	{
	}

	// through its prompt
	bool finished(const NodeRequest &c) const;
	// some node is through step 0 in this attempt
	bool passed(const NodeRequest &c) const;
	// started here, still in its prompt
	bool holds(const NodeRequest &c) const;
	// to be started here
	bool waits(const NodeRequest &c) const;
	// its step 0 may start
	bool admitted(const NodeRequest &c) const;
	// the request to give back (back) to make room for the earliest one waiting (first), if one is to be
	struct GiveBack {
		uint32_t back, first;
	};
	std::optional<GiveBack> to_give_back() const;

private:
	const std::map<uint32_t, NodeRequest> &requests;
	const Settings &set;
	const Layout &lay;
	const Directory &directory;
	int32_t top(const NodeRequest &c) const { return c.peers.top(c.attempt, directory, lay); }
};

}	// namespace protocol
