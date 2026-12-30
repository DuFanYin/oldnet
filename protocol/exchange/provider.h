// The providing side: how this node answers the asks of others. A value in memory is sent. If it must first be read, or
// produced on demand, the answer is that it is held, and the ask is kept until the value is here.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/exchange/hooks.h"
#include "protocol/exchange/kept_ask_table.h"
#include "protocol/exchange/local_values.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

class Provider {
public:
	Provider(const Env &env, const Verifier &verify, Uplink &uplink, LocalValues &local_values);
	void attach(ProvideHook *hook) { hook_ = hook; }

	// Answers a datagram's asks with one answer per value. The asks for one value, one per missing range, must
	// follow each other in the datagram. A refresh of kept asks (KeptAskRefresh) is checked before the datagram's
	// own asks change what is kept. node_record: this node's own, as of its last reconcile.
	struct AnswerResult {
		std::vector<Answer> answers;
		std::optional<KeptAskRefresh::Answer> refresh_answer;
	};
	AnswerResult answer_asks(const Datagram &datagram, const NodeRecord &node_record, Time now);
	// Node `asker` does not compute this request any more: its asks about the request's steps are dropped from
	// every local place. Its asks for the request itself and for tokens stay: its headers may still lack them.
	void drop_step_asks(int32_t asker, const RequestId &request);
	// Finishes the kept asks of one local place: sends the values that are here, and drops the asks that have
	// expired or whose value will not come. For an ask in promised_asks the value is sent only if its asker still
	// repeats the ask (Timing::ask_expires_after). held_changed: the names that came to be held or were dropped
	// since the last call for this local place. Returns the askers whose value will not come: the caller must tell
	// each of them at once.
	std::set<int32_t> answer_kept_asks(LocalPlace local_place, const std::vector<ValueName> &held_changed,
		const NodeRecord &node_record, Time now);
	// The lane's run was replaced or ended. The asks kept for it are dropped, with their places on the uplink.
	void on_run_changed();

	// For tests: which asks for held values are kept. No answer says it.
	const KeptAskTable &promised_asks(LocalPlace local_place) const { return promised_asks_[local_place]; }

private:
	Answer answer_ask(LocalPlace local_place, const Ask &ask, int32_t asker, const NodeRecord &node_record,
		const AskTimes &times);
	// The three cases: the value is in memory; it is in storage or produced on demand; neither.
	Answer answer_held(
		LocalPlace local_place, const Ask &ask, int32_t asker, const SharedBytes &bytes, const AskTimes &times);
	Answer answer_later(LocalPlace local_place, const Ask &ask, int32_t asker, const AskTimes &times);
	// What it answers of a value that it holds or will hold, with this many bytes ahead of it on the uplink.
	Answer held_answer(LocalPlace local_place, const Ask &ask, uint32_t bytes_ahead) const;
	Answer answer_missing(LocalPlace local_place, const Ask &ask, int32_t asker, const NodeRecord &node_record,
		const AskTimes &times);
	// The hook that keeps asks for what this local place has yet to produce (nullptr: nothing does).
	ProvideHook *hook_for(LocalPlace local_place) const { return local_place == LocalPlace::run ? hook_ : nullptr; }
	// A kept ask that ends now. should_send: its value is here and is sent.
	struct EndedAsk {
		bool should_send = false;
		KeptAskTable::EndedAsk ended_ask;
	};
	// First the asks in promised_asks_, then those the hook keeps.
	std::vector<EndedAsk> take_ended(LocalPlace local_place, const std::vector<ValueName> &held_changed,
		const NodeRecord &node_record, Time now);

	const Env &env_;
	Uplink &uplink_;
	LocalValues &local_values_;
	ProvideHook *hook_ = nullptr;  // nullptr: asks for what the run has yet to produce are not kept
	// By LocalPlace: the asks for values in storage or produced on demand. Each has its place on the uplink from
	// the moment it was asked (Uplink::reserve_place).
	ByLocalPlace<KeptAskTable> promised_asks_;
};

}  // namespace protocol
