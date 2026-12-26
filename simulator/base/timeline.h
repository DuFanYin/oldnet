// A run's timeline (playback/timeline.md): what happened in it, an event a line, written as it happens, for the page
// that plays the run back. The simulator's one writer of the format: every kind of event, its keys and their order, the
// JSON and the times are here, and the rest of the simulator only says that an event happened.
//
// The nodes' events are what the protocol says of itself, which comes to the simulator as its lines only
// (protocol::NodeNetwork::log): said() takes each line logged and writes those that are such events.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "simulator/base/event_queue.h"

namespace simulator {

class Timeline {
public:
	// the run's first line (timeline.md, "The run")
	struct Run {
		int stages = 0, shards_per_stage = 0, nodes = 0;
		int tokens = 0;		// a request asks for
		std::string scene;	// "destroyed", "undisturbed" or "faults"
		int destroyed = 0, blows = 0;	// "destroyed": the percent of the nodes, in how many blows
		std::string command;	// the run's arguments
		int prompt = 0;		// the prompt's tokens
	};

	// written to path (std::runtime_error: it cannot be), each event at the queue's time
	Timeline(const std::string &path, const EventQueue &queue);
	~Timeline();
	Timeline(const Timeline &) = delete;
	Timeline &operator=(const Timeline &) = delete;

	void begin(const Run &run);
	// the experiment's
	void off(int node);
	void on(int node, bool wiped);
	void request(int requester, const std::string &request);	// (the request's name, as the protocol's lines say it)
	// the requester's: one token more (counted over the run: of no request in particular when there are several); the last
	void token();
	void done();
	// a line logged (Record::log): one of the protocol's events, written; anything else, not
	void said(const std::string &line);
	void wrong(const std::string &line);	// ... one that says a check failed
	// the run is over: its result line's keys and values
	void end(const std::vector<std::pair<std::string, std::string>> &result);

	uint64_t events() const { return written; }

private:
	std::FILE *out;
	const EventQueue &queue;
	uint64_t written = 0;
	int tokens = 0;
	void event(const std::string &kind, const std::string &with);	// with: the keys after t and e, each with its comma before it
};

}	// namespace simulator
