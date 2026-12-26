// What the process gives others of the requests' logs in its storage: the logs as the owner of their values (Owner).
// A value its log holds, written or being written, is given of the storage to whoever asks it of the node while no lane
// holds it in memory (Node::asked_of), whatever stage the log is of and whether a lane runs its request or not: read
// once at a time (Logs::read), held while it is asked for. A slice of a part or of a sum the log holds whole is held as
// the whole is: asked for, the whole is read and the slice cut of it (Graph::cut), so that what a record says its log
// holds is given by whichever name it is asked. A value that could not be read is made for no one; what becomes of a
// storage that cannot read what its log holds is the node's to say (Node::input). It asks for nothing: what a log lacks
// is for a lane to take.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/values.h"
#include "protocol/io/storage.h"
#include "protocol/serving/log.h"

namespace protocol {

struct LogsExchange final : Owner {
	LogsExchange(Logs &logs, const Graph &graph, const Terms &terms, NodeStorage &store) : logs(logs), graph(graph), terms(terms), store(store) {}
	Logs &logs;
	const Graph &graph;
	const Terms &terms;
	NodeStorage &store;
	Values read{ true };	// the values read of its storage for others, held while they are asked for

	Reading reading() const override { return Reading{ -1, &no_told, terms.request.retention_steps }; }
	uint64_t held_bytes() const override { return read.bytes(); }
	bool holds(const Name &n) const override { return read.held(n) != nullptr; }
	Values::Bytes to_give(const Name &n) const override { return read.share(n); }
	void asked(const Name &n, uint64_t now, bool) override { read.asked(n, now); }	// (a log is no weight: never one more copy)
	// a log holds it, or the whole it is a slice of: read
	bool makes_on_demand(const Name &n) const override { return logs.holder(unsliced(n)) != nullptr; }
	bool will_have(const Name &n) const override { return makes_on_demand(n); }		// ... until it is read
	bool stores(const Name &n) const override { return makes_on_demand(n); }
	Give::WillHave will_have_by() const override
	{
		Give::WillHave w{};
		w.stored = logs.losses();
		return w;
	}
	void make();	// the values asked of it, read of its storage (a slice: the whole it is cut of)
	// ... and one is read whole, or was not: it, and each slice of it asked for
	void read_done(const Name &n, bool ok, std::vector<char> &&data, uint64_t now);

	bool asks() const override { return false; }
	const std::vector<Want> &wants(const Sources &, const std::vector<Peers::Changed> &, const std::vector<int32_t> &, bool &same) override
	{
		same = true;
		return none;
	}
	bool takes(const Name &) const override { return false; }
	void put(const Name &, std::vector<char> &&) override {}

private:
	const std::vector<Want> none;
	std::multimap<Name, Name> made_of;	// by the value being read: what is made of it for who asked, itself or a slice of it
};

}	// namespace protocol
