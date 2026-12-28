// The providing side: how this node answers the asks of others. A value in memory is sent. If it must first be read, or
// made on demand, the answer is that it is held, and the ask is kept until the value is here.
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
#include "protocol/membership/peer_records.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

class Provider {
public:
	Provider(const Env &env, const Verifier &verify, const PeerRecords &peer_records, Uplink &uplink,
		LocalValues &local_values);
	void attach(ProvideHook *hook) { hook_ = hook; }

	// Answers a datagram's asks with one answer per value. The asks for one value, one per missing range, must
	// follow each other in the datagram. A refresh of kept asks (KeptAskRefresh) is checked before the datagram's
	// own asks change what is kept. node_record: this node's own, as of its last reconcile.
	struct Reply {
		std::vector<Answer> answers;
		std::optional<KeptAskRefresh::Answer> refresh_answer;
	};
	Reply answer_asks(const Datagram &datagram, const NodeRecord &node_record, uint64_t now);
	// Node `asker` does not compute this request any more: its asks about the request's steps are dropped from
	// every store. Its asks for the request itself and for tokens stay: its headers may still lack them.
	void drop_step_asks(int32_t asker, const RequestId &request);
	// Finishes the kept asks of one store: sends the values that are here, and drops the asks that have expired or
	// whose value will not come. For an ask in promised_asks the value is sent only if its asker still repeats the
	// ask (Timing::ask_expires_after). held_changed: the names that came to be held or were dropped since the last
	// call for this store. Returns the askers whose value will not come: the caller must tell each of them at once.
	std::set<int32_t> answer_kept_asks(LocalStore store, const std::vector<ValueName> &held_changed,
		const NodeRecord &node_record, uint64_t now);
	// The lane's run was replaced or ended. The asks kept for it are dropped, with their places on the uplink.
	void on_run_changed();

	// For tests: which asks for held values are kept. No answer says it.
	const KeptAskTable &promised_asks(LocalStore store) const { return promised_asks_[(size_t)store]; }

private:
	Answer answer_ask(LocalStore store, const Ask &ask, int32_t asker, const NodeRecord &node_record, uint64_t now);
	// The three cases: the value is in memory; it is in storage or produced on demand; neither.
	Answer answer_held(
		LocalStore store, const Ask &ask, int32_t asker, const RunValues::Bytes &bytes, uint64_t now);
	Answer answer_later(LocalStore store, const Ask &ask, int32_t asker, uint64_t now);
	Answer answer_missing(
		LocalStore store, const Ask &ask, int32_t asker, const NodeRecord &node_record, uint64_t now);
	// The hook that keeps asks for what this store has yet to produce (nullptr: nothing does).
	ProvideHook *hook_for(LocalStore store) const { return store == LocalStore::run ? hook_ : nullptr; }
	// A kept ask that ends now. should_send: its value is here and is sent.
	struct EndedAsk {
		bool should_send = false;
		KeptAskTable::FinishedAsk finished;
	};
	// First the asks in promised_asks_, then those the hook keeps.
	std::vector<EndedAsk> take_finished(LocalStore store, const std::vector<ValueName> &held_changed,
		const NodeRecord &node_record, uint64_t now);

	const Env &env_;
	const PeerRecords &peer_records_;
	Uplink &uplink_;
	LocalValues &local_values_;
	ProvideHook *hook_ = nullptr;  // nullptr: asks for what the run has yet to produce are not kept
	// By LocalStore: the asks for values in storage or made on demand. Each has its place on the uplink from the
	// moment it was asked (Uplink::reserve_place).
	std::array<KeptAskTable, local_store_count> promised_asks_;
};

}  // namespace protocol
