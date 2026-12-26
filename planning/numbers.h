// The numbers a group goes by that a person chooses (protocol/base/settings.h: the failure timeout, the poll period),
// against the conditions the group runs in (the layout, the link, the device, the model's times): the range the
// conditions leave each, what follows of the numbers chosen (the outage and the pause that take no node as absent, the
// pause after a shard is lost), and whether each is within its range. Nothing here chooses a number. A number out of its
// range either fails a premise of the rules with no fault at all (a timeout so short that a node alive is taken as
// absent by loss alone; a poll period shorter than an answer takes), and a group is not to run so; or it only costs (a
// timeout longer than a replacement takes).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/transport/datagram.h"

namespace planning {

// What the ranges follow from (planning/budget.h makes them, of a plan's model or a simulation's). Times in seconds
struct Conditions {
	// ---- the layout
	int N = 0, G = 0, P = 0;	// nodes, stages, shards a stage
	// ---- the link and the device
	double trip_s = 0.024;		// a datagram's way at its longest
	double tick_s = 0.025;		// the protocol is called at least this often
	double up_mbit = 20;
	double loss = 0.001;		// of the datagrams, lost
	double poll_s = 0;		// what a poll takes of the coordinator's device: the larger of its link up's time for the
					// ask and its core's for the ask and the answer
	// ---- the model on the layout
	double load_s = 0;		// a shard's weights read from storage
	double pull_s = 0;		// ... pulled first of a node that stores them, by a node whose storage does not (pull_s)
	double step_s = 0;		// a step of one token on a stage, the slowest's: its compute and its waits. The fastest the
					// steps go, as a pipeline: a prompt's chunks take longer
};

// The numbers chosen (protocol::Settings')
struct Chosen {
	double timeout_s = 0, poll_s = 0, meet_s = 0;
};

struct Range {
	double least = 0, most = 0;
};

struct Numbers {
	// ---- what the conditions settle
	double ask_again_s = 0;		// A: an answer has come by then (two trips and a tick)
	int asks_least = 0;		// asks unanswered in a row before a node may be taken as absent, by the loss
	int run = 0;			// the pieces a parity is of at most
	double parity_from = 0;		// a run of fewer pieces than this saves less than its parity costs
	// ---- the ranges of the numbers chosen (each of the conditions and of the other numbers chosen)
	Range timeout_s;		// least: the most of the three after; most: what replacing a node takes (no less than the least)
	double by_asks_s = 0;		// ... the asks_least-th ask's answer is back
	double by_round_s = 0;		// ... the coordinator's device carries its round with every ask taken (no less than by_asks_s)
	double by_told_s = 0;		// ... and the oldest word of a node that is there is within it: by a half again, and by as long
					// as a node may hear nothing before it judges anew (Evidence::silence): cut off for less, it
					// has every word so much older
	Range poll_s;			// least: an answer's time; most: two of them are over in the timeout a node listens through before
					// it may take the coordinator's role
	// ---- what follows of the numbers chosen
	double absent_odds = 0;		// a node alive is taken as absent, an ask of a round, by loss alone
	double told_s = 0;		// the oldest word any node has of one that is there (told_s, of all the nodes)
	double outage_s = 0;		// a node cut off, or its process stopped, this long is taken as gone by none
	double polls_share = 0;		// of the coordinator's device, its polls with every ask answered at once
	double last_word_s = 0;		// how old the last word of a node is as it goes, with those that judge it by it, on average
	double find_s = 0;		// from a shard's last node lost to another's going there, on average
	double pause_least_s = 0;	// the pause after a shard is lost, from the fault to the next token, its replacement's storage
					// holding the shard: without the steps it replays of the request's logs
	double pull_s = 0;		// ... and what the pause is longer by where the replacement's storage does not hold the shard
	// ---- the verdict: of each number chosen out of its range, its setting's name and what is wrong: those that fail a
	// premise of the rules, and those that only cost
	struct Out {
		std::string setting, why;
	};
	std::vector<Out> fails, costs;
	void print(FILE *f, const Chosen &chosen) const;
};

// the ranges, what follows and the verdict of the numbers chosen in the conditions c
Numbers numbers(const Conditions &c, const Chosen &chosen);

// How long until what one of N nodes says has come to all by their meetings, s. Each meets another every meet_s, and what
// either knows both do then: those that know are three times as many after each round, but for the last ones, a few
// rounds more, about ln ln N (Karp et al., Randomized rumor spreading, 2000; as many here, measured with 321 to 1601
// nodes). A round is a period and a datagram's way. It is how old the oldest word is that any has of one that is there
double told_s(int N, double meet_s, double trip_s);

// A shard's weights of `bytes` bytes pulled of the one node left that stores them, s: in bulk datagrams (a piece, the bulk
// head, IP and UDP) on the giver's link up, which is never still: it has the next range read while one leaves
inline double pull_s(double bytes, double up_mbit)
{
	return bytes / (double)device::piece_bytes * (double)(device::piece_bytes + protocol::bulk_head_bytes + device::ip_udp_header_bytes) * 8 /
	       (up_mbit * 1e6);
}

// The failure timeout a group goes by where none is set, ms: the one chosen (protocol::chosen), or the least the
// conditions leave it where that is more (whole ms). The least is a premise of the rules, the most only a cost, so
// where the least is above the chosen one the least is what the chosen one's reasons pick there
double failure_timeout_ms(const Conditions &c, double chosen_ms, double poll_ms, double meet_ms);

}	// namespace planning
