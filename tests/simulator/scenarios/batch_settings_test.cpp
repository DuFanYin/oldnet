// Tests of the settings of a batch (--random N, --suite) against its runs' conditions (planning/numbers.h). If one does
// not suit them, the batch is refused as a single run is. If that one was given by hand, the batch runs and says so
// once. Options that a batch's runs set themselves are refused too.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "simulator/run/options.h"
#include "simulator/scenarios/random.h"
#include "simulator/scenarios/suite.h"
#include "tests/simulator/harness.h"

namespace simulator {

namespace {

// Takes what is written to stdout while it lives.
class CapturedStdout {
public:
	CapturedStdout()
	{
		std::fflush(stdout);
		dup2(fileno(file_), STDOUT_FILENO);
	}
	~CapturedStdout()
	{
		std::fflush(stdout);
		dup2(before_, STDOUT_FILENO);
		close(before_);
		std::fclose(file_);
	}
	CapturedStdout(const CapturedStdout &) = delete;
	CapturedStdout &operator=(const CapturedStdout &) = delete;
	std::string text()
	{
		std::fflush(stdout);
		std::rewind(file_);
		std::string all;
		for (int character = std::fgetc(file_); character != EOF; character = std::fgetc(file_))
			all += (char)character;
		return all;
	}

private:
	std::FILE *const file_ = std::tmpfile();
	const int before_ = dup(STDOUT_FILENO);
};

SimulateOptions options_with(std::vector<std::string> args, const std::vector<std::string> &more)
{
	args.insert(args.end(), more.begin(), more.end());
	SimulateOptions options;
	CHECK(parse(options, args));
	return options;
}

const std::vector<std::string> two_seeds{ "--random", "2", "--stages", "2", "--shards-per-stage", "1", "--replication",
	"2", "--extra-nodes", "1", "--shards-per-node", "1", "--n-gen", "4" };
const std::vector<std::string> two_scenarios{ "--suite", "--only", "l" };

// An answer takes 1.8 s. That is longer than the refresh interval, which is a second if none is given.
const std::vector<std::string> slow_network{ "--delay-ms", "900" };

}  // namespace

TEST(batch_settings_that_do_not_suit_the_runs_are_refused)
{
	CHECK_THROWS(random_runs(options_with(two_seeds, slow_network)), std::invalid_argument);
	CHECK_THROWS(suite(options_with(two_scenarios, slow_network)), std::invalid_argument);
}

TEST(batch_settings_given_by_hand_are_used_and_reported_once)
{
	const std::vector<std::string> given{ "--set", "refresh_interval_ms=40" };  // an answer takes longer
	const std::string line = "numbers: refresh_interval_ms as set: ";
	std::string seeds_output, scenarios_output;
	{
		CapturedStdout out;
		random_runs(options_with(two_seeds, given));
		seeds_output = out.text();
	}
	{
		CapturedStdout out;
		suite(options_with(two_scenarios, given));
		scenarios_output = out.text();
	}
	for (const std::string &output : { seeds_output, scenarios_output }) {
		CHECK(output.starts_with(line), output);
		CHECK(output.find(line, 1) == std::string::npos, output);
	}
	CHECK(seeds_output.contains("random faults, seeds 0 - 1: "), seeds_output);
	CHECK(scenarios_output.contains("2 scenarios, "), scenarios_output);
}

// A scenario's faults fall at fixed times. If its requests started at others, it would not try what it is for.
TEST(batch_of_scenarios_refuses_other_times_for_the_requests)
{
	for (const char *option : { "--start", "--stagger", "--every" })
		CHECK(suite(options_with(two_scenarios, { option, "3" })) == 2, option);
}

}  // namespace simulator
