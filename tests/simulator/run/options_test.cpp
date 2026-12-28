// Tests of simulate's options (simulator/run/options.h).
#include <expected>
#include <string>
#include <utility>
#include <vector>

#include "simulator/run/options.h"
#include "tests/check.h"

namespace simulator {

static std::expected<SimulateOptions, std::string> options_of(const std::vector<std::string> &arguments)
{
	SimulateOptions options;
	return parse(options, arguments).transform([&] { return options; });
}

TEST(options_say_which_argument_is_refused_and_why)
{
	const std::vector<std::pair<std::vector<std::string>, std::string>> refused = {
		{ { "--nonsense" }, "unknown option --nonsense" },
		{ { "--seed" }, "--seed wants a value" },
		{ { "--step-ms", "12x" }, "--step-ms 12x: not a number" },
		{ { "--n-gen", "2.5" }, "--n-gen 2.5: not a whole number" },
		{ { "--set", "nonsense=1" },
			"--set nonsense=1: not a setting=value of Settings (protocol/base/settings.h)" },
		{ { "--core", "1,2" }, "--core 1,2: not in,out,instruction_ps (ns, ns, ps), 0 or more" },
		{ { "--suite", "--events", "file" },
			"--events is of one run: not of --suite or --random with more than one" },
	};
	for (const auto &[arguments, why] : refused) {
		const std::expected<SimulateOptions, std::string> options = options_of(arguments);
		CHECK(!options, arguments[0]);
		CHECK_EQ(options.error(), why);
	}
}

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

TEST(options_refuse_a_fraction_where_a_whole_number_is_needed)
{
	for (const std::string option : { "--stages", "--n-gen", "--slow", "--seed", "--own-bytes", "--random" }) {
		CHECK(!options_of({ option, "2.5" }), option);
		CHECK(options_of({ option, "2" }), option);
	}
	CHECK(!options_of({ "--account-node", "4.5", "5", "20" }));
	CHECK_EQ(options_of({ "--n-gen", "1e3" })->n_gen, 1000);
	CHECK_EQ(options_of({ "--step-ms", "2.5" })->config.model.step_ms, 2.5);
}

TEST(options_read_a_number_as_it_is_written)
{
	CHECK_EQ(options_of({ "--step-ms", "260" })->config.model.step_ms, 260);
	CHECK_EQ(options_of({ "--step-ms", "5." })->config.model.step_ms, 5);
	CHECK_EQ(options_of({ "--loss", ".5" })->network.loss, 0.5);
	CHECK_EQ(options_of({ "--loss", "1e-3" })->network.loss, 0.001);
	CHECK_EQ(options_of({ "--seconds", "1e9" })->time_limit_s, 1e9);
	CHECK_EQ(options_of({ "--every", "-1" })->gap_after_start_s, -1);
	const std::expected<SimulateOptions, std::string> watched = options_of({ "--account-node", "4", "5", "20.5" });
	CHECK_EQ(watched->account_node, 4);
	CHECK_EQ(watched->account_from, 5);
	CHECK_EQ(watched->account_to, 20.5);
}

}  // namespace simulator
