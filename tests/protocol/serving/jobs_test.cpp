// Tests of what a lane's run makes for others when asked (protocol/serving/jobs.h).
#include "protocol/serving/jobs.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

// A job is of a value the run makes when asked: the head's part of its own shard, a stage before the last, of a step of
// its request; the rows of a step, of tables its storage holds. Asked for anything else, or before the request itself
// is here, there is none
TEST(jobs_are_of_what_the_run_makes_when_asked)
{
	OneLane w;
	Jobs jobs(w.lane, w.cmp, w.store);
	const Name head = part_name(w.r, 0, head_round, 1), rows = rows_name(w.r, 0, 0);
	w.begins();
	jobs.asked(head, 3, 100);
	CHECK(!jobs.makes(head) && !jobs.has(head) && jobs.changes() == 0);
	w.has_request();
	CHECK(w.lane.head() != nullptr);
	CHECK(jobs.makes(head) && !jobs.makes(part_name(w.r, 1, head_round, 1)) && !jobs.makes(part_name(w.r, 0, 0, 1)) && !jobs.makes(rows));
	w.res.found({}, { 0 });
	CHECK(jobs.makes(rows) && !jobs.makes(rows_name(w.r, 1, 0)));
	jobs.asked(head, 3, 100);
	CHECK(jobs.has(head) && jobs.changes() == 1 && jobs.all().at(head).from == 3 && jobs.heads_asked() == std::vector<int32_t>{ 1 });
	jobs.asked(head, 2, 200);	// (asked for still: the same job, of who asked last)
	CHECK(jobs.changes() == 2 && jobs.all().at(head).used == 200 && jobs.all().at(head).from == 2);
	jobs.asked(sum_name(w.r, 0, 0, 1), 3, 100);
	CHECK(jobs.all().size() == 1);
	CHECK(jobs.made_of(head) == std::vector<Name>{ handed_name(w.r, 1, 1) } && jobs.made_of(rows).empty());
}

// What becomes of an ask for a value the run does not hold: a step's rows whose tokens it has are read of the storage
// with nothing taken of others; the head's part, and the rows of a step whose tokens it lacks, are made of what it
// takes; of anything else there is no job
TEST(jobs_say_what_becomes_of_an_ask)
{
	OneLane w;
	Jobs jobs(w.lane, w.cmp, w.store);
	const Name rows = rows_name(w.r, 0, 0), head = part_name(w.r, 0, head_round, 1);
	w.begins();
	w.res.found({}, { 0 });
	CHECK(jobs.way(rows) == Jobs::Way::none);
	w.has_request();
	CHECK(jobs.way(rows) == Jobs::Way::read && jobs.way(head) == Jobs::Way::made && jobs.way(rows_name(w.r, 0, 2)) == Jobs::Way::made);
	CHECK(jobs.way(rows_name(w.r, 1, 0)) == Jobs::Way::none && jobs.way(handed_name(w.r, 0, 3)) == Jobs::Way::none);
}

// The head's part is given to the compute side once its shard's weights are loaded and it holds what the last stage
// hands on of the step, one at a time; a step's rows are read of its storage. Made, the job is done
TEST(jobs_begin_and_are_made)
{
	OneLane w;
	Jobs jobs(w.lane, w.cmp, w.store);
	const Name head = part_name(w.r, 0, head_round, 1), rows = rows_name(w.r, 0, 0);
	w.begins();
	w.has_request();
	w.res.found({}, { 0 });
	jobs.asked(head, 3, 100);
	jobs.begin();
	CHECK(w.cmp.heads.empty() && jobs.has(head));	// (no weights loaded)
	w.loads();
	jobs.begin();
	CHECK(w.cmp.heads.empty() && jobs.has(head));	// (what it is made of is not here)
	const std::vector<char> hidden{ 'h' };
	w.lane.put(handed_name(w.r, 1, 1), encode_handed({ 7 }, hidden));
	jobs.begin();
	jobs.begin();
	CHECK(w.cmp.heads == std::vector<int32_t>{ 1 } && jobs.has(head));
	const uint64_t before = jobs.changes();
	CHECK(jobs.head_made(1, 200) == head && !jobs.has(head) && jobs.changes() == before + 1);
	jobs.asked(rows, 2, 300);
	jobs.begin();
	jobs.begin();
	CHECK(w.store.rows == (std::vector<std::pair<int, int32_t>>{ { 0, 0 } }) && jobs.all().at(rows).making);
	jobs.made(rows, 420);
	CHECK(jobs.all().empty());
	// made and in its memory, what is asked for again is kept on from then, and is no job
	const uint64_t timeout = 1000;
	w.lane.put_made(rows, { 'r' });
	jobs.asked(rows, 2, 450);
	CHECK(jobs.all().empty() && jobs.expire(450 + timeout, timeout, w.verify) == std::vector<Name>{ head });
	CHECK(jobs.expire(451 + timeout, timeout, w.verify) == std::vector<Name>{ rows });
	w.lane.drop_made({ rows });
	// one the run makes no more goes as the jobs are begun: its storage holds the tables no more
	jobs.asked(rows, 2, 500);
	w.res.found({}, {});
	jobs.begin();
	CHECK(jobs.all().empty());
}

// What a job is made of is asked of who asked for it last: one that asked before may want it no more
TEST(jobs_are_for_who_asked_last)
{
	OneLane w;
	Jobs jobs(w.lane, w.cmp, w.store);
	const Name head = part_name(w.r, 0, head_round, 1);
	w.begins();
	w.has_request();
	w.res.found({}, { 0 });
	jobs.asked(head, 3, 100);
	const uint64_t before = jobs.changes();
	jobs.asked(head, 3, 150);
	CHECK(jobs.all().at(head).from == 3 && jobs.all().at(head).used == 150 && jobs.changes() == before);
	jobs.asked(head, 4, 200);
	CHECK(jobs.all().at(head).from == 4 && jobs.changes() == before + 1);
}

// A job nobody asked for in a timeout goes; one being read stays
TEST(jobs_go_a_timeout_after_the_last_ask)
{
	OneLane w;
	Jobs jobs(w.lane, w.cmp, w.store);
	const Name head = part_name(w.r, 0, head_round, 1), rows = rows_name(w.r, 0, 0);
	w.begins();
	w.has_request();
	w.res.found({}, { 0 });
	const uint64_t timeout = 1000;
	jobs.asked(head, 3, 100);
	jobs.asked(rows, 3, 100);
	jobs.begin();	// (the rows are being read)
	jobs.expire(500, timeout, w.verify);
	jobs.expire(1100, timeout, w.verify);
	CHECK(jobs.has(head) && jobs.has(rows));
	jobs.asked(head, 3, 600);
	jobs.expire(1101, timeout, w.verify);
	jobs.expire(1600, timeout, w.verify);
	CHECK(jobs.has(head));
	const uint64_t before = jobs.changes();
	jobs.expire(1601, timeout, w.verify);
	CHECK(!jobs.has(head) && jobs.has(rows) && jobs.changes() == before + 1);
	jobs.expire(5000, timeout, w.verify);
	CHECK(jobs.has(rows));
}

// Its own next step lacks rows its storage holds: a job as for any node that asks them, the node itself the asker; none
// when the run makes them not (no tables there), nor a second one
TEST(jobs_one_for_its_own_steps_rows)
{
	OneLane w;
	Jobs jobs(w.lane, w.cmp, w.store);
	const Name rows = rows_name(w.r, 0, 0);
	w.begins();
	w.has_request();
	CHECK(!jobs.for_own_step(rows, 100) && !jobs.has(rows));
	w.res.found({}, { 0 });
	CHECK(jobs.for_own_step(rows, 100) && jobs.has(rows) && jobs.all().at(rows).from == w.env.id && jobs.changes() == 1);
	CHECK(!jobs.for_own_step(rows, 200) && jobs.changes() == 1 && jobs.all().at(rows).used == 100);
}
