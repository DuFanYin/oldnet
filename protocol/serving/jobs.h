// What a lane's run makes for others when one asks: the head's part of its shard, a step's rows of the tables in its
// storage. A job lasts from the ask until the value is made, or until nobody asked for it for a timeout.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/names.h"
#include "protocol/io/compute.h"
#include "protocol/io/storage.h"
#include "protocol/serving/run.h"

namespace protocol {

// A value to make for others, by name: the head's part of a stage before the last, or a step's table rows. Asked for
// and not held, it is a job; once made it is a value the run holds (Values::Kept::asked) and the job ends. What a node
// gives as its storage has it, from its logs, weights and tables, is not a job.
struct Job {
	bool making = false;	// its rows are being read
	uint64_t used = 0;	// when it was last asked for
	int32_t from = -1;	// who asked, and holds what it is made of
};

class Jobs {
public:
	Jobs(const Lane &lane, ComputeSide &cmp, NodeStorage &store) : lane_(lane), cmp_(cmp), store_(store) {}

	// Whether the run makes n for an asker when it does not hold it: the head's part of its own shard, on a stage
	// before the last; or a step's rows, from tables its storage holds.
	bool makes(const Name &n) const;
	// What becomes of an ask for a value the run does not hold. none: nothing. read: it is read from the storage,
	// with nothing taken from others (a step's rows whose tokens are here). made: it is made, from what the run
	// takes from others.
	enum class Way : uint8_t { none, read, made };
	Way way(const Name &n) const { return !makes(n) ? Way::none : n.kind == Kind::rows && made_of(n).empty() ? Way::read : Way::made; }
	// What n is made from that the run may lack: for the head's part, the last stage's output of the step; for a
	// step's rows, the step's tokens it lacks.
	std::vector<Name> made_of(const Name &n) const;
	const std::map<Name, Job> &all() const { return jobs_; }
	bool has(const Name &n) const { return jobs_.count(n) > 0; }
	// version: one more at each change of which jobs there are, whether each is being read, and for whom
	uint64_t changes() const { return changed_; }
	std::vector<int32_t> heads_asked() const;	// the steps whose head's part is a job

	// `from` asks the run for n. If n is in its memory, made for who asked, it is kept on from now; else n is a job
	// from now on, or stays one, asked for as of now. If the run makes no such value, nothing happens.
	void asked(const Name &n, int32_t from, uint64_t now);
	// The lane's own next step lacks rows which its storage holds though its weights were loaded with no tables
	// there: they are read as for any node that asks them, the node itself the asker. false: no job began (the run
	// makes them not, or the job is there)
	bool for_own_step(const Name &rows, uint64_t now);
	// Begins each job that can begin: a head's part is given to the compute side, rows to the storage to read. A
	// job the run cannot make is removed.
	void begin();
	// The compute side made the head's part of a step. It is the part of the shard whose weights made it, the one
	// loaded in this load epoch, whatever shard the node is on by now and whatever became of its KV cache
	// meanwhile. Returns its name, the value made.
	Name head_made(int32_t step, uint64_t now);
	// The value is made, and is put in the run's memory (Lane::put_made): the job is done, and the value is kept
	// while it is asked for, from now.
	void made(const Name &n, uint64_t now);
	// Its rows could not be read. If the run holds them by now, the job is done and they are kept on from now; else
	// it stays a job, asked for as of now.
	void not_made(const Name &n, uint64_t now);
	// Removes the jobs nobody asked for within a timeout, and returns the values made that nobody did, by name: they
	// go from memory (Lane::drop_made). Each of the two is scanned only when its earliest may have expired
	// (Earliest).
	std::vector<Name> expire(uint64_t now, uint64_t timeout, const Verifier &verify);

private:
	const Lane &lane_;
	ComputeSide &cmp_;
	NodeStorage &store_;
	std::map<Name, Job> jobs_;
	uint64_t changed_ = 0;
	Earliest used_since_;	// when the jobs that wait to be made were last asked for: the earliest
	std::map<Name, uint64_t> made_;	// what was made and is kept while it is asked for: when it was last
	Earliest made_since_;	// ... the earliest of those
	void done(const Name &n);	// n is a job no more
	// The head's part being made for others: its step, and the load epoch it was asked in. It depends on no KV
	// cache (its input is named by the request and the step alone), so dropping a KV cache leaves it. It depends on
	// the weights loaded then, so another load ends it without a word: the compute side answers nothing asked
	// before a load.
	struct Heading {
		uint32_t epoch = 0;
		int32_t step = NONE;
	} heading_;
};

}	// namespace protocol
