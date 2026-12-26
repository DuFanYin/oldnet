// The numbers a group goes by that a person chooses (protocol/base/settings.h: the failure timeout, the poll period, the
// checkpoint interval), against the conditions the group runs in (the layout, the link,
// the device, the model's times): the range the conditions leave each, what follows of the numbers chosen (the outage and
// the pause that take no node as absent, the pause after a shard is lost), and whether each is within its range. Nothing
// here chooses a number. A number out of its range either fails a premise of the rules with no fault at all (a timeout
// so short that a node alive is taken as absent by loss alone; a poll period shorter than an answer takes), and a group
// is not to run so; or it only costs (a timeout longer than a replacement takes, checkpoints closer than one is
// completed in).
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
	int copies = 0;			// the copies of a shard's checkpoint one of its nodes gives, at the most
	// ---- the link and the device
	double trip_s = 0.024;		// a datagram's way at its longest
	double tick_s = 0.025;		// the protocol is called at least this often
	double up_mbit = 20;
	double loss = 0.001;		// of the datagrams, lost
	double poll_s = 0;		// what a poll takes of the coordinator's device: the larger of its link up's time for the
					// ask and its core's for the ask and the answer
	double storage_mbs = 0;		// a storage's read and write, MB/s (0: no limit)
	// ---- the model on the layout
	double load_s = 0;		// a shard's weights read from storage
	double pull_s = 0;		// ... pulled first of a node that stores them, by a node whose storage does not (pull_s)
	double step_s = 0;		// a step of one token on a stage, the slowest's: its compute and its waits. The fastest the
					// steps go, as a pipeline: a prompt's chunks take longer
	double token_s = 0;		// a decode token: its step through every stage, and the head
	uint64_t checkpoint_bytes = 0;	// the largest checkpoint, at the longest context
	double step_up_bytes = 0;	// what a node's link up carries a token for the steps' values, the busiest stage's
};

// The numbers chosen (protocol::Settings')
struct Chosen {
	double timeout_s = 0, poll_s = 0;
	int checkpoint_every = 0;	// 0: no checkpoints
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
	// ---- the ranges of the numbers chosen (each of the conditions and of the numbers chosen before it)
	Range timeout_s;		// least: the asks_least-th ask's answer is back, and the coordinator's device carries its
					// round with every ask taken; most: what replacing a node takes (no less than the least)
	Range poll_s;			// least: an answer's time; most: two of them are over in the timeout a node listens through before
					// it may take the coordinator's role
	Range checkpoint_every;		// least: one is completed before the next is taken (closer, those between are taken and
					// never completed); most: the steps since the completed one take no longer to compute
					// again than the rest of the pause
	// ---- what follows of the numbers chosen
	double absent_odds = 0;		// a node alive is taken as absent, an ask of a round, by loss alone
	double outage_s = 0;		// a cut this long takes no node as absent
	double pause_s = 0;		// a process stopped this long is not taken as absent
	double polls_share = 0;		// of the coordinator's device, its polls with every ask answered at once
	double low_watermark_age_s = 0;	// how old the low watermark a node goes by is at most
	double find_s = 0;		// from a shard's last node lost to the coordinator's decision, on average
	double give_s = 0;		// a giver's link up busy with a checkpoint's copies, the steps' values first
	double complete_s = 0;		// from a checkpoint step's end to the checkpoint completed, at most
	double recompute_step_s = 0;	// a step computed again: the steps go as a pipeline, as fast as its slowest stage
	double pause_least_s = 0;	// the pause after a shard is lost, from the fault to the next token, its replacement's storage
					// holding the shard: with nothing since the completed checkpoint
	double pause_most_s = 0;	// ... with a whole interval since it (no checkpoints: not said, 0)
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

// A shard's weights of `bytes` bytes pulled of the one node left that stores them, s: in ranges of range_kb KiB, each in
// bulk datagrams (a piece, the bulk head, IP and UDP) on the giver's link up. The giver holds two ranges at once and lets
// one go 4 answers' times (answer_s: two trips and a tick) after it was last asked for, so a pair takes their two times
// on its link and those four
inline double pull_s(double bytes, double up_mbit, double answer_s, int range_kb)
{
	const double range = range_kb * 1024.0;
	const double on_link = range / (double)device::piece_bytes *
			       (double)(device::piece_bytes + protocol::bulk_head_bytes + device::ip_udp_header_bytes) * 8 / (up_mbit * 1e6);
	return bytes / range / 2 * (2 * on_link + 4 * answer_s);
}

// The failure timeout a group goes by where none is set, ms: the one chosen (protocol::chosen), or the least the
// conditions leave it where that is more (whole ms). The least is a premise of the rules, the most only a cost, so
// where the least is above the chosen one the least is what the chosen one's reasons pick there
double failure_timeout_ms(const Conditions &c, double chosen_ms);

}	// namespace planning
