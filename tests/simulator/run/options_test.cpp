// Tests of simulate's options (simulator/run/options.h): how a number may be written.
#include <optional>
#include <string>
#include <vector>

#include "simulator/run/options.h"
#include "tests/check.h"

namespace simulator {

static std::optional<SimulateOptions> options_of(const std::vector<std::string> &arguments)
{
	SimulateOptions options;
	return parse(options, arguments) ? std::optional(options) : std::nullopt;
}

// The whole text must be a number: one with something after it is refused, and so is a text that is none.
TEST(options_refuse_a_value_that_is_not_a_number)
{
	const std::vector<std::vector<std::string>> refused = {
		{ "--step-ms", "12x" },
		{ "--step-ms", "x" },
		{ "--step-ms", "" },
		{ "--n-gen", "4O" },
		{ "--loss", "1%" },
		{ "--seconds", "nan" },
		{ "--storage-mbs", "20mb" },
		{ "--account-node", "4n", "5", "20" },
		{ "--account-node", "4", "5s", "20" },
		{ "--account-node", "4", "5", "20s" },
	};
	for (const std::vector<std::string> &arguments : refused)
		CHECK(!options_of(arguments), arguments[0] + " " + arguments[1]);
}

// An option that takes a whole number refuses a fraction.
TEST(options_refuse_a_fraction_where_a_whole_number_is_needed)
{
	for (const std::string option : { "--stages", "--n-gen", "--slow", "--seed", "--own-bytes", "--random" }) {
		CHECK(!options_of({ option, "2.5" }), option);
		CHECK(options_of({ option, "2" }), option);
	}
	CHECK(!options_of({ "--account-node", "4.5", "5", "20" }));
	CHECK(options_of({ "--n-gen", "1e3" })->n_gen == 1000);
	CHECK(options_of({ "--step-ms", "2.5" })->config.model.step_ms == 2.5);
}

TEST(options_read_a_number_as_it_is_written)
{
	CHECK(options_of({ "--step-ms", "260" })->config.model.step_ms == 260);
	CHECK(options_of({ "--step-ms", "5." })->config.model.step_ms == 5);
	CHECK(options_of({ "--loss", ".5" })->network.loss == 0.5);
	CHECK(options_of({ "--loss", "1e-3" })->network.loss == 0.001);
	CHECK(options_of({ "--seconds", "1e9" })->time_limit_s == 1e9);
	CHECK(options_of({ "--every", "-1" })->gap_after_start_s == -1);
	const std::optional<SimulateOptions> watched = options_of({ "--account-node", "4", "5", "20.5" });
	CHECK(watched->account_node == 4);
	CHECK(watched->account_from == 5);
	CHECK(watched->account_to == 20.5);
}

}  // namespace simulator
