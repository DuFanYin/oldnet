// What a program of experiments/ is given: its command line, and the numbers in the files that it reads.
#pragma once
#include <string>
#include <vector>

namespace experiments {

// The number that the whole text is, at least `least`: none of these programs takes one below 0. Of int, uint64_t and
// double. Throws std::invalid_argument, which says of `what` that it is not that.
template <class Number> Number to_number(const std::string &text, const std::string &what, Number least = 0);

// The options in order, each with the values that it takes. A value that is missing or not such a number throws
// std::invalid_argument.
class Arguments {
public:
	Arguments(int argc, char **argv);
	bool next_option();  // goes on to the next one. False: there is none
	const std::string &option() const { return option_; }
	// The option's next value.
	std::string text();
	template <class Number> Number number() { return to_number<Number>(text(), option_); }
	std::vector<int> rising_numbers(int least);  // "a,b,..", each larger than the one before

private:
	std::vector<std::string> words_;
	size_t next_ = 0;
	std::string option_;
};

}  // namespace experiments
