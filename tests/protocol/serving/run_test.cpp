// Tests of a lane's run (protocol/serving/run.h) on a lane alone: what it made for others stays in its memory while it
// is asked for.
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/serving/jobs.h"
#include "protocol/serving/run.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

// A value made for others is held from when it was made. Not asked for in a timeout, it goes: at just a timeout it
// stays. Asked for again, it is kept a timeout from then. A step's value does not go by time, nor one made for others
// that its own step took since
TEST(lane_keeps_what_it_made_while_it_is_asked_for)
{
	OneLane w;
	w.begins();
	w.has_request();
	Jobs jobs(w.lane, w.cmp, w.store);
	const Name rows = rows_name(w.r, 0, 0), head = part_name(w.r, 0, head_round, 1), step = handed_name(w.r, 0, 1);
	const uint64_t timeout = 1000;
	const auto made = [&](const Name &n, uint64_t at) {
		jobs.made(n, at);
		w.lane.put_made(n, std::vector<char>{ 'm' });
	};
	const auto looks = [&](uint64_t now) { w.lane.drop_made(jobs.expire(now, timeout, w.verify)); };
	made(rows, 100);
	made(head, 100);
	w.lane.put(step, encode_handed({ 7 }, std::vector<char>{ 's' }));
	CHECK(w.lane.held(rows) && w.lane.held(head) && w.lane.held(step));
	looks(500);
	jobs.asked(head, 3, 600);
	looks(1100);
	CHECK(w.lane.held(rows) && w.lane.held(head));
	looks(1101);
	CHECK(!w.lane.held(rows) && w.lane.held(head) && w.lane.held(step));
	looks(1600);
	CHECK(w.lane.held(head));
	looks(1601);
	CHECK(!w.lane.held(head) && w.lane.held(step));
	// one made later than those gone is looked at in its own time
	made(rows, 5000);
	looks(6000);
	CHECK(w.lane.held(rows));
	looks(6001);
	CHECK(!w.lane.held(rows) && w.lane.held(step));
	made(rows, 7000);
	w.lane.put(rows, { 't' });
	looks(8001);
	CHECK(w.lane.held(rows));
}

// A value read of a log in its storage is put into its memory when its next steps take it of its log and it is not
// there: of the lane's request, of a step past its KV cache and no further than it asks ahead. And its next step waits
// for the storage alone when it is the one held back, none being computed
TEST(lane_takes_what_was_read_of_its_log)
{
	OneLane w(1);	// (on the last stage: it takes what stage 0 hands on)
	w.begins();
	w.has_request();
	const std::vector<char> bytes = encode_handed({ 7 }, std::vector<char>{ 's' });
	const Name taken = handed_name(w.r, 0, 0), other = handed_name(RequestId{ 6, 1 }, 0, 0);
	w.logs.put(LogId{ w.r, 1 }, taken, std::make_shared<const std::vector<char>>(bytes), w.store);
	w.lane.read_from_log(taken, bytes);
	CHECK(!w.lane.held(taken) && !w.lane.held_back());	// (no KV cache yet: none of its steps takes it)
	std::optional<Name> rows;
	w.loads();
	CHECK(w.lane.next(rows) && w.lane.run()->kv.cache == EMPTY && w.lane.of_log(taken));
	w.lane.read_from_log(other, bytes);
	w.lane.read_from_log(handed_name(w.r, 0, 1), bytes);	// (no log holds it)
	CHECK(!w.lane.held(other) && !w.lane.held(handed_name(w.r, 0, 1)));
	w.lane.read_from_log(taken, bytes);
	CHECK(w.lane.held(taken) && *w.lane.held(taken) == bytes && !w.lane.held_back());
	// two steps of another request's log wait to be written: its next step, which has all it takes, waits for them
	const LogId others{ other.request, 1 };
	for (int32_t i = 0; i < steps_unwritten_most; i++)
		w.logs.put(others, handed_name(other.request, 0, i), std::make_shared<const std::vector<char>>(bytes), w.store);
	CHECK(!w.lane.next(rows) && !w.lane.run()->kv.step && w.lane.held_back() && w.lane.steps_held_back() == 1);
	w.logs.find(others)->wrote(other);
	CHECK(w.lane.next(rows) && w.lane.run()->kv.step && !w.lane.held_back());
}
